"""Assemble the measured FP16 breakdown of the nine allconv convolutions (GVSoC magia_v4, 2x2).

    python hw_cost/parse_fp16_breakdown.py

Inputs, all measured on GVSoC with the pinned SDK and the official input:
  ../resnet8_redmule/results/allconv-timing/nodes.csv       baseline node profile (no extra prints)
  ../resnet8_redmule/results/allconv-diagnostic/dispatch.json  RedMulE device cycles per job
  results/hw_cost/fp16_split_run/split.txt                 run 1: pack / gemm / bias stamps
  results/hw_cost/fp16_split_run2/run.log                  run 2: the same + data-in stamps

For every convolution the slowest tile of the baseline profile is used (as in
profile.txt, aggregation "crit"). Sub-phase stamps come from the same tile of the
instrumented runs; the baseline phase minus the stamped parts is kept as a residual,
so the parts always add up to the baseline node cycles.

Output: results/hw_cost/fp16_breakdown.csv (+ .json with the run-1 vs run-2 check)
"""
from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REDMULE = ROOT.parent / "resnet8_redmule" / "results"
OUT = ROOT / "results" / "hw_cost"
CONV_NODES = [0, 3, 6, 10, 11, 14, 18, 19, 22]
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def stamped(path: Path, tag: str) -> dict[int, list[dict]]:
    """{tile: [line dict per convolution, in network order]}"""
    per_tile = defaultdict(list)
    for line in path.read_text(errors="replace").splitlines():
        line = ANSI.sub("", line)
        if f"[{tag}]" not in line:
            continue
        kv = dict(re.findall(r"(\w+)=(\d+)", line.split(f"[{tag}]", 1)[1]))
        per_tile[int(kv["tile"])].append({k: int(v) for k, v in kv.items()})
    return per_tile


def main():
    nodes = defaultdict(dict)
    for r in csv.DictReader((REDMULE / "allconv-timing" / "nodes.csv").open()):
        nodes[int(r["node_idx"])][int(r["hid"])] = {k: int(r[k]) for k in
                                                    ("node_cycles", "alloc", "in", "cmp", "out", "snc")}
    dispatch = json.loads((REDMULE / "allconv-diagnostic" / "dispatch.json").read_text())
    device = {int(t): [j["device_cycles"] for j in jobs] for t, jobs in dispatch["per_tile_finished"].items()}
    run1 = stamped(OUT / "fp16_split_run" / "split.txt", "SPLIT")
    run2 = stamped(OUT / "fp16_split_run2" / "run.log", "SPLIT")
    run2_in = stamped(OUT / "fp16_split_run2" / "run.log", "SPLITIN")
    for name, d in (("run1 SPLIT", run1), ("run2 SPLIT", run2), ("run2 SPLITIN", run2_in)):
        if sorted(d) != [0, 1, 2, 3] or any(len(v) != 9 for v in d.values()):
            raise ValueError(f"{name}: expected 9 lines for each of the 4 tiles")

    rows, check = [], []
    for i, node in enumerate(CONV_NODES):
        tile = max(nodes[node], key=lambda h: nodes[node][h]["node_cycles"])
        b = nodes[node][tile]
        s1, s2, si = run1[tile][i], run2[tile][i], run2_in[tile][i]
        if (s1["M"], s1["K"], s1["N"]) != (s2["M"], s2["K"], s2["N"]) or (si["M"], si["N"]) != (s2["M"], s2["N"]):
            raise ValueError(f"node {node}: shapes differ between runs")
        dev = device[tile][i]
        other = b["node_cycles"] - b["alloc"] - b["in"] - b["cmp"] - b["out"] - b["snc"]
        row = {
            "layer": f"conv_{i}", "onnx_node": node, "critical_tile": tile,
            "M": s2["M"], "K_padded": s2["K"], "N": s2["N"],
            "x_bytes_fp16": si["xbytes"], "w_bytes_fp16": si["wbytes"],
            "node_cycles": b["node_cycles"], "alloc": b["alloc"],
            "data_in": b["in"], "x_dma": si["x_dma"], "w_dma": si["w_dma"], "bias_broadcast": si["bias_bcast"],
            "data_in_residual": b["in"] - si["x_dma"] - si["w_dma"] - si["bias_bcast"],
            # compute split from run 1: its only extra print comes after the last stamp, while
            # run 2 also prints inside data-in, which shifts the tiles against each other
            "compute": b["cmp"], "im2col_pack": s1["pack"], "gemm_step": s1["gemm"],
            "gemm_device": dev, "gemm_launch_wait": s1["gemm"] - dev, "bias_add": s1["bias"],
            "compute_residual": b["cmp"] - s1["pack"] - s1["gemm"] - s1["bias"],
            "data_out": b["out"], "sync": b["snc"], "other": other,
        }
        rows.append(row)
        check.append({"layer": row["layer"], **{f"{k}_run1": s1[k] for k in ("pack", "gemm", "bias")},
                      **{f"{k}_run2": s2[k] for k in ("pack", "gemm", "bias")}})
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "fp16_breakdown.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    spread = {k: max(abs(c[f"{k}_run2"] - c[f"{k}_run1"]) / c[f"{k}_run1"] for c in check) * 100
              for k in ("pack", "gemm", "bias")}
    (OUT / "fp16_breakdown.json").write_text(json.dumps(
        {"source": "GVSoC magia_v4 2x2, SDK 20bb60c2, GVSoC b64a8405, allconv FP16, official input",
         "tile": "slowest tile of the baseline node profile",
         "compute_split_from": "run 1", "data_in_split_from": "run 2",
         "max_run1_vs_run2_difference_pct": {k: round(v, 2) for k, v in spread.items()},
         "run_check": check}, indent=1) + "\n")
    tot = {k: sum(r[k] for r in rows) for k in rows[0] if isinstance(rows[0][k], int) and k not in
           ("onnx_node", "critical_tile", "M", "K_padded", "N")}
    print(f"{'layer':7} {'node':>6} {'alloc':>6} {'x_dma':>6} {'w_dma':>6} {'biasBC':>7} {'pack':>7} "
          f"{'gemm':>6} {'launch':>6} {'bias':>6} {'out':>5} {'rest':>6}")
    for r in rows + [{"layer": "total", **tot}]:
        rest = r["data_in_residual"] + r["compute_residual"] + r["sync"] + r["other"]
        print(f"{r['layer']:7} {r['node_cycles']:>6} {r['alloc']:>6} {r['x_dma']:>6} {r['w_dma']:>6} "
              f"{r['bias_broadcast']:>7} {r['im2col_pack']:>7} {r['gemm_device']:>6} {r['gemm_launch_wait']:>6} "
              f"{r['bias_add']:>6} {r['data_out']:>5} {rest:>6}")
    print("largest run-1 vs run-2 difference: " + ", ".join(f"{k} {v:.1f} %" for k, v in spread.items()))


if __name__ == "__main__":
    main()
