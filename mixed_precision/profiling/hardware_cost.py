"""Hardware cost table per layer and precision (input for the later search / HAQ).

    python profiling/hardware_cost.py

Two kinds of numbers, kept apart in results/hardware_cost.csv:

* analytic (exact for any precision): MACs, weight bytes, input / im2col bytes,
  and BitOPs = MACs x weight bits x activation bits (the cost proxy used by
  HAQ-style searches when no measured latency exists);
* measured on GVSoC (FP16 only, today): full-node cycles of the allconv
  baseline (slowest tile, profiling run) and RedMulE's own GEMM cycles per
  tile, read from ../resnet8_redmule/results.

FP8 / INT8 / INT4 cycle columns stay empty until those paths exist in the
simulator: the pinned SDK always programs RedMulE with ARITH = 0x480 (FP16),
LightRedmule v2 only decodes FP16 and FP8 (op_foramt_parser), and its integer
GEMM helpers are not reachable. Replace the empty cells once measured.

Cycles per precision (measured FP16 breakdown + model for FP8/INT8/INT4) are in
profiling/cycle_model.py, which writes results/latency_lut.csv.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from profiling.layer_info import layer_table      # noqa: E402

REDMULE_RESULTS = ROOT.parent / "resnet8_redmule" / "results"
BITS = {"FP16": 16, "FP8_E4M3": 8, "INT8": 8, "INT4": 4}
STATUS = {
    "FP16": "measured: GVSoC allconv baseline (2026-11-08)",
    "FP8_E4M3": "not measured: SDK programs FP16 only; GVSoC FP8 GEMM accumulates in FP8",
    "INT8": "not measured: no reachable integer GEMM in LightRedmule v2",
    "INT4": "not measured: no INT4 datapath / packing in RedMulE",
}


def measured_fp16():
    node_cycles, device_cycles = {}, {}
    timing = REDMULE_RESULTS / "allconv-timing.json"
    if timing.exists():
        for l in json.loads(timing.read_text())["layers"]:
            node_cycles[l["node"]] = l["redmule_conv_cycles"]
    dispatch = REDMULE_RESULTS / "allconv-diagnostic" / "dispatch.json"
    if dispatch.exists():
        d = json.loads(dispatch.read_text())
        for job in d["per_tile_finished"]["0"]:      # tile 0; all four tiles report the same
            device_cycles[job["expected_node_in_network_order"]] = job["device_cycles"]
    return node_cycles, device_cycles


def main():
    layers = layer_table(ROOT / "models" / "resnet8_fp16.onnx")
    node_cycles, device_cycles = measured_fp16()
    rows = []
    for l in layers:
        w_elems = 1
        for d in l["weight_shape"].split("x"):
            w_elems *= int(d)
        in_elems = 1
        for d in l["input_shape"].split("x"):
            in_elems *= int(d)
        for prec, b in BITS.items():
            measured = prec == "FP16" and l["on_redmule"]
            rows.append({
                "layer": l["layer"], "onnx_node": l["onnx_node"], "precision": prec,
                "weight_bits": b, "act_bits": b, "MACs": l["MACs"],
                "BitOPs": l["MACs"] * b * b,
                "weight_bytes": w_elems * b // 8,
                "input_bytes": in_elems * b // 8,
                "im2col_bytes": l["M"] * l["K"] * b // 8,
                "fp16_full_node_cycles": node_cycles.get(l["onnx_node"], "") if measured else "",
                "redmule_gemm_cycles_per_tile": device_cycles.get(l["onnx_node"], "") if measured else "",
                "status": STATUS[prec] if l["on_redmule"] else "runs on Spatz (not RedMulE)",
            })
    out = ROOT / "results" / "hardware_cost.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"{'precision':10} {'weights (B)':>12} {'im2col X (B)':>13} {'BitOPs':>16} {'vs FP16':>8}")
    base = sum(r["BitOPs"] for r in rows if r["precision"] == "FP16")
    for prec in BITS:
        sel = [r for r in rows if r["precision"] == prec]
        bops = sum(r["BitOPs"] for r in sel)
        print(f"{prec:10} {sum(r['weight_bytes'] for r in sel):12,} {sum(r['im2col_bytes'] for r in sel):13,} "
              f"{bops:16,} {bops / base:8.3f}")
    nc = sum(v for v in node_cycles.values())
    dc = sum(v for v in device_cycles.values())
    print(f"\nmeasured FP16: 9 conv nodes {nc:,} cycles (full node), RedMulE GEMM {dc:,} cycles per tile")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
