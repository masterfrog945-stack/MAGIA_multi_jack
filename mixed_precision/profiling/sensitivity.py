"""Layer-wise precision sensitivity: lower ONE layer at a time, keep the rest FP16.

    python profiling/sensitivity.py                # main study: 1 + 9 x 3 = 28 evaluations
    python profiling/sensitivity.py --ablation     # extra studies (W-only / A-only, per-tensor,
                                                   # FP8 variants, FP8 accumulation, fc layer)
    python profiling/sensitivity.py --report-only  # rebuild the Markdown report and figure

All decisions use the val split (5,000 CIFAR-10 test images, disjoint from the
5,000 'test' images kept for final reporting). Activation ranges come from
1,000 training images. Quantization is fake quantization with FP32
accumulation unless an experiment says otherwise.

Outputs (results/):
    layer_sensitivity.csv            main study, one row per (layer, precision)
    layer_sensitivity_ablation.csv   ablation studies
    layer_sensitivity.md             wide tables for both
    layer_sensitivity.png / .svg     figure of the main study
    layer_sensitivity_meta.json      settings, baseline, calibration clips
    accuracy.csv                     every evaluated configuration is appended
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import platform
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch                                                              # noqa: E402

from evaluate import Evaluator, append_accuracy, compare, result_row      # noqa: E402
from quantization.mixed_quant import QuantConfig                          # noqa: E402

RESULTS = ROOT / "results"
CONV_LAYERS = [f"conv_{i}" for i in range(9)]

MAIN = [  # (column name, layer spec)
    ("FP8", {"weight": "FP8_E4M3", "activation": "FP8_E4M3"}),
    ("INT8", {"weight": "INT8", "activation": "INT8"}),
    ("INT4", {"weight": "INT4", "activation": "INT4"}),
]
E4M3 = {"weight": "FP8_E4M3", "activation": "FP8_E4M3"}
ABLATION = [  # (study, column, layer spec, layers)
    ("weight_vs_activation", "W4/A16", {"weight": "INT4", "activation": "FP16"}, CONV_LAYERS),
    ("weight_vs_activation", "W16/A4", {"weight": "FP16", "activation": "INT4"}, CONV_LAYERS),
    ("weight_vs_activation", "W8/A16", {"weight": "INT8", "activation": "FP16"}, CONV_LAYERS),
    ("weight_vs_activation", "W16/A8", {"weight": "FP16", "activation": "INT8"}, CONV_LAYERS),
    ("weight_vs_activation", "W-E4M3/A16", {"weight": "FP8_E4M3", "activation": "FP16"}, CONV_LAYERS),
    ("weight_vs_activation", "W16/A-E4M3", {"weight": "FP16", "activation": "FP8_E4M3"}, CONV_LAYERS),
    ("int_weight_granularity", "INT8 per-tensor W",
     {"weight": "INT8", "activation": "INT8", "weight_granularity": "tensor"}, CONV_LAYERS),
    ("int_weight_granularity", "INT4 per-tensor W",
     {"weight": "INT4", "activation": "INT4", "weight_granularity": "tensor"}, CONV_LAYERS),
    ("fp8_format", "E5M2", {"weight": "FP8_E5M2", "activation": "FP8_E5M2"}, CONV_LAYERS),
    ("fp8_format", "E4M3 pow2-scaled", {**E4M3, "fp8_scaling": "pow2"}, CONV_LAYERS),
    ("fp8_accumulation", "E4M3 + FP16 acc", {**E4M3, "accumulation": "fp16"}, CONV_LAYERS),
    ("fp8_accumulation", "E4M3 + FP8 acc (RNE)", {**E4M3, "accumulation": "fp8_e4m3"}, CONV_LAYERS),
    ("fp8_accumulation", "E4M3 + FP8 acc (GVSoC)", {**E4M3, "accumulation": "fp8_e4m3_gvsoc"}, CONV_LAYERS),
    ("fc_layer", "FP8", E4M3, ["fc"]),
    ("fc_layer", "INT8", {"weight": "INT8", "activation": "INT8"}, ["fc"]),
    ("fc_layer", "INT4", {"weight": "INT4", "activation": "INT4"}, ["fc"]),
]
NETWORK_ABLATION = [  # (study, column, policy) applied to the whole network at once
    ("fp16_accumulation", "all convs FP16 acc", {c: {"accumulation": "fp16"} for c in CONV_LAYERS}),
]
FIELDS = ["study", "column", "layer", "onnx_node", "weight", "activation", "overrides", "images", "correct",
          "top1_pct", "delta_pp", "ci95_pp", "lost", "gained", "agreement_pct", "kl_vs_fp16", "seconds"]


def row(study, column, layer, node, spec, run, base, seconds):
    c = compare(run, base)
    overrides = {k: v for k, v in spec.items() if k not in ("weight", "activation")}
    return {"study": study, "column": column, "layer": layer, "onnx_node": node,
            "weight": spec.get("weight", "FP16"), "activation": spec.get("activation", "FP16"),
            "overrides": json.dumps(overrides) if overrides else "", "images": len(run.labels),
            "correct": run.correct, "top1_pct": f"{run.top1:.2f}", "delta_pp": f"{c['delta_pp']:+.2f}",
            "ci95_pp": f"{c['ci95_pp']:.2f}", "lost": c["lost"], "gained": c["gained"],
            "agreement_pct": f"{c['agreement_pct']:.2f}", "kl_vs_fp16": f"{c['kl_vs_fp16']:.3e}",
            "seconds": f"{seconds:.1f}"}


def write_csv(path: Path, rows: list[dict]):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def run_study(ev: Evaluator, jobs, split, limit, out_csv: Path):
    base = ev.baseline(split, limit)
    nodes = {n: m.onnx_index for n, m in ev.model.mac_layers.items()}
    rows = [row("baseline", "FP16", "-", "-", {}, base, base, 0.0)]
    acc_rows = [result_row("sensitivity/FP16 baseline", base, base)]
    print(f"FP16 baseline on {split}: {base.top1:.2f} % ({base.correct}/{len(base.labels)})")
    for study, column, policy, layer, spec in jobs:
        t0 = time.time()
        run = ev.run(policy, split, limit)
        dt_s = time.time() - t0
        r = row(study, column, layer, nodes.get(layer, "-"), spec, run, base, dt_s)
        rows.append(r)
        acc_rows.append(result_row(f"sensitivity/{study}/{column}/{layer}", run, base))
        print(f"  {study:22s} {column:24s} {layer:8s} top-1 {r['top1_pct']:>6} %  "
              f"delta {r['delta_pp']:>6} pp (+-{r['ci95_pp']})  [{dt_s:5.1f} s]", flush=True)
        write_csv(out_csv, rows)          # keep partial results if interrupted
    append_accuracy(acc_rows)
    return rows


def main_jobs():
    return [("main", col, {layer: spec}, layer, spec) for layer in CONV_LAYERS for col, spec in MAIN]


def ablation_jobs():
    jobs = [(study, col, {layer: spec}, layer, spec) for study, col, spec, layers in ABLATION for layer in layers]
    jobs += [(study, col, policy, "all", {}) for study, col, policy in NETWORK_ABLATION]
    return jobs


# --------------------------------------------------------------------------- report
def read_csv(path: Path) -> list[dict]:
    return list(csv.DictReader(path.open())) if path.exists() else []


def wide_table(rows, columns, layers, value="delta_pp"):
    base = next(r for r in rows if r["study"] == "baseline")
    cell = {(r["layer"], r["column"]): r for r in rows if r["study"] != "baseline"}
    head = "| Layer | Node | FP16 top-1 | " + " | ".join(columns) + " |"
    lines = [head, "|" + "---|" * (3 + len(columns))]
    for layer in layers:
        cells = []
        for col in columns:
            r = cell.get((layer, col))
            cells.append("" if r is None else f"{r['top1_pct']} ({r[value]})")
        node = next((r["onnx_node"] for r in rows if r["layer"] == layer), "")
        lines.append(f"| {layer} | {node} | {base['top1_pct']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_report():
    main = read_csv(RESULTS / "layer_sensitivity.csv")
    abl = read_csv(RESULTS / "layer_sensitivity_ablation.csv")
    meta = json.loads((RESULTS / "layer_sensitivity_meta.json").read_text()) \
        if (RESULTS / "layer_sensitivity_meta.json").exists() else {}
    out = ["# Layer-wise precision sensitivity (ResNet-8, CIFAR-10)", "",
           f"Split: **{meta.get('split', 'val')}** ({meta.get('images', '?')} images). One layer is lowered, "
           "all others stay FP16. Cells: top-1 % (change vs all-FP16 in percentage points). "
           "Fake quantization with FP32 accumulation unless stated.", ""]
    if main:
        out += ["## Main study (W and A at the same precision)", "",
                wide_table(main, [c for c, _ in MAIN], CONV_LAYERS), ""]
    if abl:
        abl_base = [r for r in abl if r["study"] == "baseline"]
        for study in dict.fromkeys(r["study"] for r in abl if r["study"] != "baseline"):
            rows = abl_base + [r for r in abl if r["study"] == study]
            cols = list(dict.fromkeys(r["column"] for r in rows if r["study"] == study))
            layers = list(dict.fromkeys(r["layer"] for r in rows if r["study"] == study))
            out += [f"## Ablation: {study}", "", wide_table(rows, cols, layers), ""]
    (RESULTS / "layer_sensitivity.md").write_text("\n".join(out))
    if main:
        plot(main, meta)


def plot(rows, meta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid, surface = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    colors = {"FP8": "#2a78d6", "INT8": "#eb6834", "INT4": "#1baf7a"}
    labels = {"FP8": "FP8 E4M3", "INT8": "INT8 (W8A8)", "INT4": "INT4 (W4A4)"}
    cols = [c for c, _ in MAIN]
    info = {}
    info_path = RESULTS / "layer_info.json"
    if info_path.exists():
        info = {l["layer"]: l for l in json.loads(info_path.read_text())["layers"]}
    total = sum(l["MACs"] for l in info.values()) or 1
    cell = {(r["layer"], r["column"]): r for r in rows if r["study"] == "main"}
    fig, ax = plt.subplots(figsize=(8.4, 6.4), dpi=150)
    fig.patch.set_facecolor(surface)
    ax.set_facecolor(surface)
    h, cap = 0.24, 6.0                               # bars beyond `cap` pp are cut and labelled
    for j, col in enumerate(cols):
        ys, vals, errs = [], [], []
        for i, layer in enumerate(CONV_LAYERS):
            r = cell.get((layer, col))
            if r is None:
                continue
            ys.append(i + (j - 1) * (h + 0.03))
            vals.append(-float(r["delta_pp"]))      # plot the accuracy LOSS (positive = worse)
            errs.append(float(r["ci95_pp"]))
        shown = [min(v, cap) for v in vals]
        ax.barh(ys, shown, height=h, color=colors[col], label=labels[col], zorder=3)
        keep = [k for k, v in enumerate(vals) if v <= cap]
        ax.errorbar([vals[k] for k in keep], [ys[k] for k in keep], xerr=[errs[k] for k in keep],
                    fmt="none", ecolor=ink2, elinewidth=0.8, capsize=0, zorder=4, alpha=0.7)
        for y, v, e in zip(ys, vals, errs):
            if v > cap:
                ax.text(cap - 0.08, y, f"{v:.1f} pp  →", va="center", ha="right", fontsize=8,
                        color="white", fontweight="bold", zorder=5)
            elif v >= 0.5:
                ax.text(v + e + 0.08, y, f"{v:.1f}", va="center", ha="left", fontsize=7.5, color=ink2, zorder=5)
    ax.set_xlim(-0.8, cap)
    ticks = []
    for layer in CONV_LAYERS:
        l = info.get(layer)
        ticks.append(f"{layer}  (node {l['onnx_node']}, {l['kernel']}/{l['stride'][0]}, "
                     f"{100 * l['MACs'] / total:.0f}% MACs)" if l else layer)
    ax.set_yticks(range(len(CONV_LAYERS)), ticks, color=ink, fontsize=8.5)
    ax.invert_yaxis()
    ax.axvline(0, color=ink2, linewidth=1, zorder=2)
    ax.grid(axis="x", color=grid, linewidth=0.8, zorder=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(axis="x", colors=ink2, labelsize=8.5)
    ax.tick_params(axis="y", length=0)
    base = next(r for r in rows if r["study"] == "baseline")
    ax.set_xlabel(f"Top-1 loss vs all-FP16, percentage points (all-FP16 = {base['top1_pct']} % on "
                  f"{meta.get('images', '?')} val images)\nWhisker: 95 % paired confidence interval. "
                  f"Bars longer than {cap:.0f} pp are cut and labelled.", color=ink2, fontsize=8.5)
    ax.set_title("ResNet-8 on CIFAR-10: one layer lowered at a time, others FP16",
                 color=ink, fontsize=11, loc="left", pad=26)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=8.5,
              labelcolor=ink, handlelength=1.2, borderaxespad=0.2)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(RESULTS / f"layer_sensitivity.{ext}", facecolor=surface)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="val", choices=["val", "test", "test_full"])
    ap.add_argument("--limit", type=int, help="first N images only (quick check)")
    ap.add_argument("--ablation", action="store_true", help="run the ablation studies instead of the main one")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    if args.report_only:
        build_report()
        return
    if args.split != "val":
        print("NOTE: precision decisions should be taken on 'val'; other splits are for reporting.")
    torch.set_grad_enabled(False)
    ev = Evaluator(QuantConfig())
    meta = {"date": dt.datetime.now().isoformat(timespec="seconds"), "split": args.split,
            "images": args.limit or len(ev.splits[args.split].y), "config": asdict(QuantConfig()),
            "calibration_images": ev.calib.images, "torch": torch.__version__, "python": platform.python_version(),
            "notes": "single-layer fake quantization; FP16 graph (every node output rounded to FP16)"}
    if args.ablation:
        run_study(ev, ablation_jobs(), args.split, args.limit, RESULTS / "layer_sensitivity_ablation.csv")
    else:
        rows = run_study(ev, main_jobs(), args.split, args.limit, RESULTS / "layer_sensitivity.csv")
        meta["baseline_top1_pct"] = rows[0]["top1_pct"]
        meta["act_clips"] = {f"{k[0]}/INT{k[1]}/{k[2]}": v for k, v in ev.calib._clips.items()}
        meta["act_amax"] = {n: s["amax"] for n, s in ev.calib.stats.items()}
        (RESULTS / "layer_sensitivity_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    build_report()
    print("wrote results/layer_sensitivity*.{csv,md,png,svg}")


if __name__ == "__main__":
    main()
