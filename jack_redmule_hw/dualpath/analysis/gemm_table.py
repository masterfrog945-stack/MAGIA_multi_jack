"""Table of RedMulE GEMM cycles per ResNet-8 convolution on the clocked MAGIA RTL.

Reads results/gemm/jobs-*.log of run_gemm_rtl.sh, one per program ("### format FMT
first=FIRST"; FP16 runs as two programs of four layers): per tile, the i-th REDMULE_JOB line
(busy cycles, counted like RedMulE's testbench "hwpe cycles") of a program belongs to its case
i, i.e. layer FIRST + i, and every case's JACK_GEMM line gives the number of wrong outputs.
(Its core_cycles field is 0: CV32E40P comes out of reset with mcycle inhibited.) Writes
results/gemm/gemm_cycles.csv and gemm_table.md, next to the 2026-12-01 numbers of
dual_path_redmule_2026-12-08/hw/docs/layer_latency.md (RedMulE testbench without stalls, GVSoC).
"""
import csv
import re
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results/gemm"
LAYERS = [(0, 16, 32, 256), (3, 16, 144, 256), (10, 32, 16, 64), (11, 32, 144, 64),
          (14, 32, 288, 64), (18, 64, 32, 16), (19, 64, 288, 16), (22, 64, 576, 16)]
FORMATS = ["fp16", "e4m3", "int8", "int4"]
# docs/layer_latency.md (2026-12-01): node -> (FP16, FP8 E4M3, INT8, INT4)
TB = {0: (2170, 1317, 1317, 1317), 3: (9338, 4964, 4964, 2653), 10: (677, 677, 677, 677),
      11: (4698, 2500, 2500, 1357), 14: (9306, 4698, 4698, 2500), 18: (586, 357, 357, 357),
      19: (4682, 2378, 2378, 1268), 22: (9290, 4682, 4682, 2378)}
GVSOC = {0: (2110, 1326, 1326, 1326), 3: (9308, 4948, 4948, 2900), 10: (686, 686, 686, 686),
         11: (4684, 2500, 2500, 1476), 14: (9292, 4684, 4684, 2500), 18: (574, 366, 366, 366),
         19: (4676, 2372, 2372, 1276), 22: (9284, 4676, 4676, 2372)}


def main():
    busy = {f: defaultdict(dict) for f in FORMATS}
    cases = {}
    for path in sorted(RESULTS.glob("jobs-*.log")):
        text = path.read_text(encoding="utf-8", errors="replace")
        fmt, first = re.match(r"### format (\w+) first=(\d+)\n", text).groups()
        first = int(first)
        seen = defaultdict(int)
        for tile, cycles in re.findall(r"REDMULE_JOB tile=(\d+) start=\d+ cycles=(\d+)", text):
            tile = int(tile)
            busy[fmt][tile][first + seen[tile]] = int(cycles)
            seen[tile] += 1
        for tile, case, core, bad, outputs in re.findall(
                r"JACK_GEMM tile=(\d+) case=(\d+) core_cycles=(\d+) bad=(\d+) outputs=(\d+)", text):
            cases[fmt, int(tile), first + int(case)] = (int(core), int(bad), int(outputs))
    busy = {f: {t: [per[i] for i in sorted(per)] for t, per in tiles_.items()}
            for f, tiles_ in busy.items()}
    tiles = sorted(busy[FORMATS[0]])
    for fmt in FORMATS:
        for t in tiles:
            if len(busy[fmt][t]) != len(LAYERS):
                raise SystemExit(f"{fmt} tile {t}: {len(busy[fmt][t])} RedMulE jobs, expected {len(LAYERS)}")
            if sorted(c for (f, tt, c) in cases if f == fmt and tt == t) != list(range(len(LAYERS))):
                raise SystemExit(f"{fmt} tile {t}: missing JACK_GEMM lines")
    rows = []
    for li, (node, m, k, n) in enumerate(LAYERS):
        for fi, fmt in enumerate(FORMATS):
            per_tile = [busy[fmt][t][li] for t in tiles]
            bad = sum(cases[fmt, t, li][1] for t in tiles)
            rows.append(dict(node=node, M=m, K=k, N=n, format=fmt,
                             busy_tile0=per_tile[0], busy_min=min(per_tile), busy_max=max(per_tile),
                             bad_outputs=bad, outputs_per_tile=cases[fmt, tiles[0], li][2],
                             tb_cycles=TB[node][fi], gvsoc_cycles=GVSOC[node][fi]))
    with open(RESULTS / "gemm_cycles.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def get(node, fmt, key="busy_tile0"):
        return next(r[key] for r in rows if r["node"] == node and r["format"] == fmt)

    lines = ["| Node | GEMM M x K x N | FP16 | FP8 E4M3 | INT8 | INT4 | 8-bit x | INT4 x | "
             "tiles equal | vs. RedMulE tb (FP16 / 8-bit / INT4) |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |"]
    totals = defaultdict(int)
    for node, m, k, n in LAYERS:
        weight = 2 if node == 3 else 1          # node 6 has node 3's shape
        vals = {fmt: get(node, fmt) for fmt in FORMATS}
        for fmt in FORMATS:
            totals[fmt] += weight * vals[fmt]
            totals["tb_" + fmt] += weight * get(node, fmt, "tb_cycles")
            totals["gv_" + fmt] += weight * get(node, fmt, "gvsoc_cycles")
        equal = all(r["busy_min"] == r["busy_max"] for r in rows if r["node"] == node)
        diffs = " / ".join(f"{vals[f] - get(node, f, 'tb_cycles'):+d}" for f in ("fp16", "int8", "int4"))
        lines.append(f"| {'3, 6' if node == 3 else node} | {m} x {k} x {n} | {vals['fp16']:,} | "
                     f"{vals['e4m3']:,} | {vals['int8']:,} | {vals['int4']:,} | "
                     f"{vals['fp16'] / vals['int8']:.2f} | {vals['fp16'] / vals['int4']:.2f} | "
                     f"{'yes' if equal else 'no'} | {diffs} |")
    lines.append(f"| **9 convolutions** | | **{totals['fp16']:,}** | **{totals['e4m3']:,}** | "
                 f"**{totals['int8']:,}** | **{totals['int4']:,}** | "
                 f"**{totals['fp16'] / totals['int8']:.2f}** | **{totals['fp16'] / totals['int4']:.2f}** | | "
                 f"tb totals {totals['tb_fp16']:,} / {totals['tb_int8']:,} / {totals['tb_int4']:,} |")
    bad = sum(r["bad_outputs"] for r in rows)
    lines += ["", f"Tiles: {len(tiles)}; jobs per tile: {len(LAYERS) * len(FORMATS)}; "
              f"wrong outputs over all tiles: {bad}.",
              f"GVSoC totals (2026-12-01): {totals['gv_fp16']:,} / {totals['gv_int8']:,} / {totals['gv_int4']:,}."]
    (RESULTS / "gemm_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
