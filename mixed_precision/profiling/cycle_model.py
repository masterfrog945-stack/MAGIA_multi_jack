"""Hardware cost model: cycles of each RedMulE convolution per precision (latency LUT).

    python profiling/cycle_model.py          # results/latency_lut.csv + results/hw_cost/*

Built on MEASURED FP16 data (GVSoC magia_v4, 2x2 tiles, allconv kernel; slowest tile per node):
results/hw_cost/fp16_breakdown.csv, produced by hw_cost/parse_fp16_breakdown.py from the
baseline profile, two instrumented runs (hw_cost/run_split_profile.sh) and the RedMulE trace.
At FP16 the model returns exactly these measured cycles. For the other formats each measured
part is scaled by what changes with element width, and nothing else:

  part                  measured FP16 (9 convs)   how it changes with precision
  x / w DMA             10,611 / 10,977           bytes moved (a fixed 100-cycle setup does not scale)
  CV32 bias broadcast   158,891                   unchanged (scalar FP16 stores; 'fused' removes it)
  Spatz im2col / pack   464,764                   only the per-element share scales with the Spatz
                                                  element width (>= 8 bit); the per-row and per-task
                                                  overhead stays (fit: 2,858 + K (170 + 1.25 N))
  cast / nibble pack    0                         extra Spatz elementwise passes (0.48 cycles/element, fit)
  RedMulE GEMM          49,922                    ideal M K N / 64 divided by the format's MAC-rate
                                                  factor, plus the measured fixed overhead
  launch / wait         1,411                     unchanged
  bias add (Spatz)      13,026                    + one elementwise pass for integer outputs (dequant)
  alloc, out, sync, ... 19,560                    unchanged (output stays FP16 for batch norm)

MAC-rate factor of the GEMM (relative to today's FP16 array, 64 MACs/cycle):
  FP16 1; FP8 1 (GVSoC LightRedmule rule: elem_size 1 doubles the elements per access and the
  cycles per iteration, so MACs/cycle stay the same); W8A8 2 and W4A4 4: the hardware track's
  RedMulE patch (jack_redmule_hw/mixed/redmule-mixed.patch, 2026-11-29) reads each 16-bit FMA
  operand word as 2 INT8 or 4 INT4 values (MCNFIG1.integer_mode 0 FP16, 1 W4A4, 2 W8A8).
  The patch has no W8A4 / W4A8 mode: those run in W8A8 mode (2x), a 4-bit weight is stored
  as 8 bits, and a 4-bit activation is stored packed and unpacked by Spatz before the GEMM.

Scenarios (where activations live, which decides DMA, im2col and conversion costs):
  dropin   only the convolution changes: activations stay FP16 in L2 and through im2col,
           a Spatz pass casts B to the GEMM format; weights are converted offline.
  lowprec  activations are stored in the layer's activation format by the node that produces
           them (conversion fused into that node's existing pass, not counted); DMA and im2col
           move fewer bytes; Spatz has no 4-bit type, so 4-bit activations need a packing pass.
bias_broadcast: keep (today's kernel) | fused (bias added per channel in the Spatz bias stage,
the CV32 broadcast loop removed; independent of precision).

Network cycles: the non-convolution nodes keep their measured cost, and the profiled ratio
is applied to the 774,200-cycle network measured with profiling off.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quantization.mixed_quant import parse_precision                 # noqa: E402

BREAKDOWN = ROOT / "results" / "hw_cost" / "fp16_breakdown.csv"
REDMULE = ROOT.parent / "resnet8_redmule" / "results"
OUT = ROOT / "results" / "hw_cost"
CONVS = [f"conv_{i}" for i in range(9)]
FORMATS = {"FP16": ("FP16", "FP16"), "FP8": ("FP8_E4M3", "FP8_E4M3"), "INT8": ("INT8", "INT8"),
           "W8A4": ("INT8", "INT4"), "W4A8": ("INT4", "INT8"), "INT4": ("INT4", "INT4")}
SCENARIOS = ("dropin", "lowprec")
REDMULE_MACS_PER_CYCLE = 64           # H x W of the magia_v4 array: ideal = M K N / 64 (fits every job)


@dataclass(frozen=True)
class Assumptions:
    dma_setup_cycles: float = 100.0   # part of a DMA transfer that does not scale with bytes
    nibble_pack_passes: float = 1.0   # Spatz elementwise passes per element to pack 4-bit values
    dequant_passes: float = 1.0       # Spatz passes per output element after an integer GEMM
    fp8_mac_factor: float = 1.0       # GVSoC LightRedmule timing rule
    int8_mac_factor: float = 2.0      # redmule-mixed.patch: 2 INT8 products per 16-bit FMA word
    int4_mac_factor: float = 4.0      # redmule-mixed.patch: 4 INT4 products per 16-bit FMA word


def hw_bits(name: str) -> tuple[str, int]:
    """('fp' | 'int', bits the hardware actually stores/processes)."""
    p = parse_precision(name)
    if p.kind == "int":
        return "int", 4 if p.bits <= 4 else 8 if p.bits <= 8 else 16
    if p.kind == "float":
        return "fp", p.bits
    return "fp", 16                    # FP32 policies are treated as FP16 on the hardware


def mac_factor(w: tuple[str, int], a: tuple[str, int], ass: Assumptions) -> float:
    if w == ("fp", 16) or a == ("fp", 16):
        return 1.0
    if "fp" in (w[0], a[0]):
        return ass.fp8_mac_factor
    if w[1] == 4 and a[1] == 4:
        return ass.int4_mac_factor                            # W4A4 mode
    return ass.int8_mac_factor                                # W8A8 mode (also W8A4 / W4A8)


def stored_weight_bits(w: tuple[str, int], a: tuple[str, int]) -> int:
    """W4A8 runs in W8A8 mode, so its weights are kept as 8-bit values."""
    if w == ("int", 4) and a != ("int", 4):
        return 8
    return w[1]


class CycleModel:
    def __init__(self, scenario: str = "lowprec", bias_broadcast: str = "keep",
                 assumptions: Assumptions = Assumptions()):
        if scenario not in SCENARIOS or bias_broadcast not in ("keep", "fused"):
            raise ValueError("scenario: dropin | lowprec; bias_broadcast: keep | fused")
        self.scenario, self.bias_broadcast, self.a = scenario, bias_broadcast, assumptions
        rows = list(csv.DictReader(BREAKDOWN.open()))
        self.meas = {r["layer"]: {k: (v if k == "layer" else float(v)) for k, v in r.items()} for r in rows}
        K, N, M = (np.array([self.meas[c][k] for c in CONVS]) for k in ("K_padded", "N", "M"))
        pack = np.array([self.meas[c]["im2col_pack"] for c in CONVS])
        X = np.c_[np.ones(9), K, K * N]
        self.pack_fit = np.linalg.lstsq(X, pack, rcond=None)[0]            # c, per-row, per-element
        bias = np.array([self.meas[c]["bias_add"] for c in CONVS])
        self.bias_fit = np.linalg.lstsq(np.c_[np.ones(9), M * N], bias, rcond=None)[0]
        self.spatz_elem = float(self.bias_fit[1])                            # cycles per element
        nodes = {}
        for r in csv.DictReader((REDMULE / "allconv-timing" / "nodes.csv").open()):
            n = int(r["node_idx"])
            nodes[n] = max(nodes.get(n, 0), int(r["node_cycles"]))
        self.profile_total = sum(nodes.values())                             # 803,091 (profiling on)
        self.conv_total = sum(self.meas[c]["node_cycles"] for c in CONVS)
        self.network_fp16 = json.loads((REDMULE / "allconv-timing.json").read_text())["network_redmule_conv_cycles"]
        self._cache = {}

    # ------------------------------------------------------------------ one layer
    def layer(self, layer: str, w_name: str, a_name: str) -> dict:
        key = (layer, w_name, a_name)
        if key in self._cache:
            return self._cache[key]
        m, A = self.meas[layer], self.a
        w, a = hw_bits(w_name), hw_bits(a_name)
        K, N, M = m["K_padded"], m["N"], m["M"]
        dma = lambda cyc, ratio: min(cyc, A.dma_setup_cycles) + max(cyc - A.dma_setup_cycles, 0) * ratio
        a_bytes_l2 = a[1] / 8 if self.scenario == "lowprec" else 2.0
        x_dma = dma(m["x_dma"], a_bytes_l2 / 2)
        w_dma = dma(m["w_dma"], (stored_weight_bits(w, a) / 8) / 2)
        broadcast = 0.0 if self.bias_broadcast == "fused" else m["bias_broadcast"]
        c, p_row, p_elem = self.pack_fit
        share = p_elem * K * N / (c + p_row * K + p_elem * K * N)           # per-element share of im2col
        spatz_bytes = max(a[1], 8) / 8 if self.scenario == "lowprec" else 2.0
        pack = m["im2col_pack"] * (1 - share + share * spatz_bytes / 2)
        cast = 0.0
        if a != ("fp", 16):
            passes = 0.0
            if self.scenario == "dropin":
                passes += 1.0                                                # FP16 -> GEMM format
            if a[1] == 4:
                passes += A.nibble_pack_passes      # no 4-bit RVV type: pack (W4A4) or unpack (W8A4)
            cast = passes * self.spatz_elem * K * N
        ideal = M * K * N / REDMULE_MACS_PER_CYCLE
        overhead = m["gemm_device"] - ideal
        gemm = overhead + ideal / mac_factor(w, a, A)
        integer = "int" in (w[0], a[0]) and ("fp", 16) not in (w, a)
        bias = m["bias_add"] + (A.dequant_passes * self.spatz_elem * M * N if integer else 0.0)
        fixed = (m["alloc"] + m["data_in_residual"] + m["compute_residual"] + m["data_out"]
                 + m["sync"] + m["other"])
        parts = {"x_dma": x_dma, "w_dma": w_dma, "bias_broadcast": broadcast, "im2col_pack": pack,
                 "cast_pack": cast, "gemm_launch_wait": m["gemm_launch_wait"], "gemm_device": gemm,
                 "bias_or_dequant": bias, "data_out": m["data_out"], "fixed_other": fixed - m["data_out"]}
        out = {**parts, "total": sum(parts.values())}
        self._cache[key] = out
        return out

    # ------------------------------------------------------------------ whole network
    def conv_cycles(self, policy: dict) -> float:
        """policy: {layer: (weight precision, activation precision)}; missing layers are FP16."""
        return sum(self.layer(c, *policy.get(c, ("FP16", "FP16")))["total"] for c in CONVS)

    def network_cycles(self, policy: dict) -> float:
        """Estimated whole-network cycles with profiling off (FP16 policy -> 774,200)."""
        profiled = self.profile_total - self.conv_total + self.conv_cycles(policy)
        return self.network_fp16 * profiled / self.profile_total

    def describe(self) -> dict:
        return {"scenario": self.scenario, "bias_broadcast": self.bias_broadcast, **asdict(self.a),
                "pack_fit": {"constant": self.pack_fit[0], "per_row": self.pack_fit[1],
                             "per_element": self.pack_fit[2]},
                "spatz_elementwise_cycles_per_element": self.spatz_elem,
                "bias_add_fit_constant": float(self.bias_fit[0]),
                "profile_total_fp16": self.profile_total, "conv_total_fp16": self.conv_total,
                "network_fp16_profiling_off": self.network_fp16}


# ---------------------------------------------------------------------- outputs
def write_outputs():
    OUT.mkdir(parents=True, exist_ok=True)
    lut, net = [], []
    models = {(s, b): CycleModel(s, b) for s in SCENARIOS for b in ("keep", "fused")}
    for (s, b), cm in models.items():
        for fmt, (wp, ap) in FORMATS.items():
            for c in CONVS:
                m, r = cm.meas[c], cm.layer(c, wp, ap)
                measured = fmt == "FP16" and b == "keep"
                lut.append({"layer_id": c, "M": int(m["M"]), "K": int(m["K_padded"]), "N": int(m["N"]),
                            "format": fmt, "gemm_cycles": round(r["gemm_device"]),
                            "total_cycles": round(r["total"]), "scenario": s, "bias_broadcast_option": b,
                            "onnx_node": int(m["onnx_node"]), "weight": wp, "activation": ap,
                            **{(k + "_cycles" if k == "bias_broadcast" else k): round(v)
                               for k, v in r.items() if k not in ("gemm_device", "total")},
                            "source": "measured (GVSoC)" if measured else "model from measured FP16"})
            pol = {c: (wp, ap) for c in CONVS}
            conv, total = cm.conv_cycles(pol), cm.network_cycles(pol)
            net.append({"scenario": s, "bias_broadcast": b, "all_convs": fmt, "conv_cycles": round(conv),
                        "network_cycles": round(total), "speedup_vs_fp16": round(cm.network_fp16 / total, 3)})
    with (ROOT / "results" / "latency_lut.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(lut[0]))
        w.writeheader()
        w.writerows(lut)
    with (OUT / "network_cycles.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(net[0]))
        w.writeheader()
        w.writerows(net)
    base = models[("lowprec", "keep")]
    meas = base.meas
    gemm = sum(meas[c]["gemm_device"] for c in CONVS)
    bound = 1 / (1 - gemm / base.profile_total)
    (OUT / "model_parameters.json").write_text(json.dumps(
        {"models": {f"{s}/{b}": cm.describe() for (s, b), cm in models.items()},
         "gemm_share_of_profiled_network": gemm / base.profile_total,
         "amdahl_bound_infinitely_fast_gemm": bound}, indent=1, default=float) + "\n")
    return lut, net, models, bound


def plot(models, net, bound):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid, surface = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    meas = models[("lowprec", "keep")].meas
    parts = [("Spatz im2col / pack", ["im2col_pack"], "#2a78d6"),
             ("CV32 bias broadcast", ["bias_broadcast"], "#eb6834"),
             ("RedMulE GEMM", ["gemm_device"], "#1baf7a"),
             ("DMA (X, W in; Y out)", ["x_dma", "w_dma", "data_out"], "#eda100"),
             ("Spatz bias add", ["bias_add"], "#e87ba4"),
             ("alloc, launch, sync, rest", ["alloc", "gemm_launch_wait", "data_in_residual",
                                            "compute_residual", "sync", "other"], "#b8b6b0")]
    fig, ax = plt.subplots(figsize=(8.6, 5.0), dpi=150)
    fig.patch.set_facecolor(surface)
    ax.set_facecolor(surface)
    for i, c in enumerate(CONVS):
        left = 0.0
        for name, keys, col in parts:
            v = sum(meas[c][k] for k in keys)
            ax.barh(i, v, left=left, color=col, height=0.62, edgecolor=surface, linewidth=1,
                    label=name if i == 0 else None)
            left += v
        ax.text(left + 1500, i, f"{left / 1000:.0f}k", va="center", fontsize=8, color=ink2)
    ax.set_yticks(range(9), [f"{c} (node {int(meas[c]['onnx_node'])}, K={int(meas[c]['K_padded'])}, "
                             f"N={int(meas[c]['N'])})" for c in CONVS], fontsize=8.5, color=ink)
    ax.invert_yaxis()
    ax.set_xlim(0, 152000)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
    ax.grid(axis="x", color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(axis="x", colors=ink2, labelsize=8.5)
    ax.tick_params(axis="y", length=0)
    tot = sum(meas[c]["node_cycles"] for c in CONVS)
    share = lambda keys: 100 * sum(meas[c][k] for c in CONVS for k in keys) / tot
    fig.suptitle(f"Measured FP16 convolution time: im2col {share(['im2col_pack']):.0f} %, "
                 f"bias broadcast {share(['bias_broadcast']):.0f} %, RedMulE GEMM {share(['gemm_device']):.0f} %",
                 x=0.012, ha="left", fontsize=10.5, color=ink)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=8,
              labelcolor=ink, handlelength=1.0, columnspacing=1.2, borderaxespad=0.2)
    ax.set_xlabel("Cycles of the slowest tile (GVSoC magia_v4, 2x2 tiles, allconv kernel, official input)",
                  color=ink2, fontsize=8.5)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"fp16_breakdown.{ext}", facecolor=surface)
    plt.close(fig)

    # network cycles for uniform formats
    fmts = ["FP16", "FP8", "INT8", "W8A4", "W4A8", "INT4"]
    series = [("dropin", "keep", "Drop-in: activations stay FP16, cast on Spatz", "#b8b6b0"),
              ("lowprec", "keep", "Low-precision activations in L2", "#2a78d6"),
              ("lowprec", "fused", "Low-precision + bias broadcast removed", "#1baf7a")]
    val = {(r["scenario"], r["bias_broadcast"], r["all_convs"]): r["network_cycles"] for r in net}
    fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=150)
    fig.patch.set_facecolor(surface)
    ax.set_facecolor(surface)
    w = 0.26
    base = models[("lowprec", "keep")].network_fp16
    for j, (s, b, label, col) in enumerate(series):
        xs = [i + (j - 1) * (w + 0.02) for i in range(len(fmts))]
        ys = [base / val[(s, b, f)] for f in fmts]
        ax.bar(xs, ys, width=w, color=col, label=label, zorder=3)
        for x, y in zip(xs, ys):
            ax.text(x, y + 0.02, f"{y:.2f}", ha="center", fontsize=7, color=ink2)
    ax.axhline(1.0, color=ink2, linewidth=1, linestyle=(0, (4, 3)), zorder=4)
    ax.set_xticks(range(len(fmts)), [f"all {f}" for f in fmts], fontsize=8.5, color=ink)
    ax.set_ylim(0, 1.65)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.1f}x"))
    ax.grid(axis="y", color=grid, linewidth=0.8)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax.tick_params(colors=ink2, labelsize=8.5)
    ax.set_ylabel(f"Whole-network speedup vs measured FP16 ({base:,} cycles)", color=ink2, fontsize=8.5)
    ax.set_title(f"Lower precision pays through data layout, not the multiplier "
                 f"(GEMM-only bound {bound:.3f}x)", loc="left", fontsize=10.5, color=ink, pad=28)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=7.6,
              labelcolor=ink, handlelength=1.2, borderaxespad=0.2)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"network_cycles.{ext}", facecolor=surface)
    plt.close(fig)


def main():
    lut, net, models, bound = write_outputs()
    cm = models[("lowprec", "keep")]
    # sanity: FP16 reproduces the measurement exactly
    for c in CONVS:
        assert abs(cm.layer(c, "FP16", "FP16")["total"] - cm.meas[c]["node_cycles"]) < 1e-6, c
    assert abs(cm.network_cycles({}) - cm.network_fp16) < 1e-6
    print(f"{'scenario':9} {'bias bc':7} " + " ".join(f"{f:>9}" for f in FORMATS))
    for s in SCENARIOS:
        for b in ("keep", "fused"):
            row = {r["all_convs"]: r for r in net if r["scenario"] == s and r["bias_broadcast"] == b}
            print(f"{s:9} {b:7} " + " ".join(f"{row[f]['network_cycles']:>9,}" for f in FORMATS))
            print(f"{'':17} " + " ".join(f"{row[f]['speedup_vs_fp16']:>8.3f}x" for f in FORMATS))
    print(f"GEMM share of the profiled network {100 * (1 - 1 / bound):.1f} % -> Amdahl bound {bound:.3f}x")
    plot(models, net, bound)
    print("wrote results/latency_lut.csv, results/hw_cost/{network_cycles.csv,model_parameters.json,*.png}")


if __name__ == "__main__":
    main()
