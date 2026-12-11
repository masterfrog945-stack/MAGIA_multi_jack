"""ResNet-8 estimate for RedMulE's packed formats (FP8, INT8, INT4) on MAGIA.

Built from the measured FP16 baseline profile plus one fact measured in the RTL. Second
version (2026-11-30); the first version assumed that 8-bit operands run at FP16 speed
(Jack's design point), which its "first estimate" lines below reproduce.

Inputs:
  * baseline_nodes.csv, a copy of results/allconv-timing/nodes.csv (GVSoC magia_v4, 2x2 tiles,
    FP16 allconv baseline): per node and tile, the phases alloc / in (DMA in) / cmp (compute) /
    out (DMA out) / snc (sync) in cycles.
  * RedMulE device cycles per convolution (GVSoC trace, from the baseline README).
  * From RedMulE's RTL testbench (docs/redmule_integration.md): a packed job takes exactly the
    cycles of an FP16 job with the same number of 16-bit elements; FP8 and INT8 put 2 values in
    an element, INT4 puts 4.

For each convolution, take the slowest tile and split the node into
  IN, OUT = DMA in / out,  RM = RedMulE device cycles,
  SP  = cmp - RM (Spatz im2col / packing / bias add plus launch and wait overhead),
  FIX = everything else (alloc, sync, other).

RedMulE with L values per element:
  RM_L = OVH + C * E / K,  C = M*K*N / 64 (the cycles at 64 MACs per cycle),
  OVH = RM - C (per-job overhead in the measured cycles: setup, fill, drain),
  E = the reduction length in elements, K / L, except that RedMulE runs any reduction of at
  most 8 elements as 16 elements (redmule_tiler.sv: MinimumSizeN = 2 * Height).

Scenarios: factors on IN, OUT and SP, and L for RedMulE (L = 1: FP16 speed). FIX and the
non-convolution nodes are unchanged. "8-bit data": activations and weights are 8 bits in
memory, so the DMA moves half the bytes (with INT16 outputs, as built, this needs a small
conversion to INT8 before the next layer; with packed INT8 outputs, step 2, it does not).
INT4 data still move as 8 bits because Spatz has no 4-bit element type. Requantization runs
in RedMulE's output stage, so it costs no Spatz time.

usage: python3 int8_estimate.py [nodes.csv]
"""

import csv
import os
import sys
from collections import defaultdict

# Default: the copy of results/allconv-timing/nodes.csv shipped next to this script.
NODES_CSV = sys.argv[1] if len(sys.argv) > 1 else \
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "baseline_nodes.csv")

# RedMulE device cycles per tile for each convolution node (baseline README / dispatch.json).
REDMULE = {0: 2110, 3: 9308, 6: 9308, 10: 686, 11: 4684, 14: 9292, 18: 574, 19: 4676, 22: 9284}
# Per-tile GEMM shape (M, K, N), MAGIA naming: M output rows, K reduction, N output columns.
SHAPE = {0: (16, 32, 256), 3: (16, 144, 256), 6: (16, 144, 256), 10: (32, 16, 64),
         11: (32, 144, 64), 14: (32, 288, 64), 18: (64, 32, 16), 19: (64, 288, 16),
         22: (64, 576, 16)}
BASELINE_NETWORK_PROFILING_OFF = 774_200
HEIGHT = 8                    # compute elements per RedMulE row in MAGIA
MINIMUM_N = 2 * HEIGHT        # redmule_tiler.sv: reductions of <= HEIGHT elements run as 16

# name, factor on IN, factor on OUT, values per element L, factor on SP
SCENARIOS = [
    ("GEMM only, 2 per element (FP8 / INT8)", 1.0, 1.0, 2, 1.0),
    ("GEMM only, 4 per element (INT4)", 1.0, 1.0, 4, 1.0),
    ("FP8 / INT8, 8-bit data, conservative", 0.5, 0.5, 2, 1.0),
    ("FP8 / INT8, 8-bit data, optimistic", 0.5, 0.5, 2, 0.5),
    ("INT4 GEMM, 8-bit data, conservative", 0.5, 0.5, 4, 1.0),
    ("INT4 GEMM, 8-bit data, optimistic", 0.5, 0.5, 4, 0.5),
    ("first estimate: INT8 at FP16 speed, cons.", 0.5, 0.5, 1, 1.0),
    ("first estimate: INT8 at FP16 speed, opt.", 0.5, 0.5, 1, 0.5),
]


def redmule_cycles(node, lanes):
    """RedMulE cycles of a convolution with `lanes` values per 16-bit element."""
    m, k, n = SHAPE[node]
    c = m * k * n / 64                      # the FP16 job has K elements along the reduction
    elements = k // lanes
    if elements <= HEIGHT:
        elements = MINIMUM_N
    return (REDMULE[node] - c) + c * elements / k


rows = defaultdict(list)
with open(NODES_CSV) as f:
    for r in csv.DictReader(f):
        rows[int(r["node_idx"])].append(r)

# Slowest tile per node.
crit = {n: max(rs, key=lambda r: int(r["node_cycles"])) for n, rs in rows.items()}
network_profile = sum(int(r["node_cycles"]) for r in crit.values())

print(f"{'node':>4} {'M x K x N':>12} {'base':>7} {'IN':>6} {'OUT':>4} {'RM':>5} {'OVH':>4}"
      f" {'RM_2':>5} {'RM_4':>5} {'SP':>7} {'FIX':>5}")
tot = defaultdict(float)
scen = defaultdict(int)
for n in sorted(REDMULE):
    r = crit[n]
    base = int(r["node_cycles"])
    din, dout, cmp_ = int(r["in"]), int(r["out"]), int(r["cmp"])
    rm = REDMULE[n]
    sp = cmp_ - rm
    fix = base - din - cmp_ - dout
    m, k, nn = SHAPE[n]
    ovh = rm - m * k * nn / 64
    for key, v in (("base", base), ("in", din), ("out", dout), ("rm", rm), ("ovh", ovh),
                   ("rm2", redmule_cycles(n, 2)), ("rm4", redmule_cycles(n, 4)),
                   ("sp", sp), ("fix", fix)):
        tot[key] += v
    for name, f_in, f_out, lanes, f_sp in SCENARIOS:
        scen[name] += round(f_in * din + f_out * dout + redmule_cycles(n, lanes)
                            + f_sp * sp + fix)
    print(f"{n:>4} {f'{m}x{k}x{nn}':>12} {base:>7} {din:>6} {dout:>4} {rm:>5} {ovh:>4.0f}"
          f" {redmule_cycles(n, 2):>5.0f} {redmule_cycles(n, 4):>5.0f} {sp:>7} {fix:>5}")

print(f"{'conv':>4} {'total':>12} {tot['base']:>7.0f} {tot['in']:>6.0f} {tot['out']:>4.0f}"
      f" {tot['rm']:>5.0f} {tot['ovh']:>4.0f} {tot['rm2']:>5.0f} {tot['rm4']:>5.0f}"
      f" {tot['sp']:>7.0f} {tot['fix']:>5.0f}")

base = tot["base"]
other = network_profile - base
print()
print(f"network (profiling on): {network_profile} cycles, convolutions {base:.0f} "
      f"({100 * base / network_profile:.1f}%), other nodes {other:.0f}")
print(f"share of the 9 convolutions: DMA in {100 * tot['in'] / base:.1f}%, "
      f"DMA out {100 * tot['out'] / base:.1f}%, RedMulE {100 * tot['rm'] / base:.1f}% "
      f"(of which per-job overhead {tot['ovh']:.0f} cycles), Spatz + overhead "
      f"{100 * tot['sp'] / base:.1f}%, fixed {100 * tot['fix'] / base:.1f}%")
print()
for name, *_ in SCENARIOS:
    conv = scen[name]
    net = other + conv
    speedup = network_profile / net
    print(f"{name:<42} convolutions {conv:>7} ({base / conv:.2f}x), network {net:>7.0f} "
          f"({speedup:.2f}x), about {round(BASELINE_NETWORK_PROFILING_OFF / speedup):,} "
          f"cycles with profiling off")
print(f"(FP16 baseline with profiling off: {BASELINE_NETWORK_PROFILING_OFF:,} cycles)")
