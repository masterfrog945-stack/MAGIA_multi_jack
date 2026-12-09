# Dual-path RedMulE on the clocked MAGIA RTL (2026-12-08)

Hardware: `dual_path_redmule_2026-12-08/hw` (FP16 FMA plus a Jack-style INT unit per compute
element; INT32 partial sums inside the engine; output stage `sat16(floor(acc/2^s + 1/2))`).
MAGIA 34e5023 (2 x 2 tiles), SDK 20bb60c2, CV32E40P with Zfinx, Verilator 5.052, one simulator
binary for every run (sha a2b93486...). A passive monitor in each tile prints the cycles with
`redmule_busy` high per job, as RedMulE's own testbench counts them.

## 1. Cycles of RedMulE's GEMM per convolution and tile (Table tab:layerformats)

All four tiles run every case at the same time from their own L1; every output bit is checked.
32 cases x 4 tiles, 0 wrong outputs; the four tiles take identical cycles.

| Node | GEMM M x K x N | FP16 | FP8 E4M3 | INT8 | INT4 | 8-bit x | INT4 x |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 16 x 32 x 256 | 2,170 | 1,317 | 1,317 | 1,317 | 1.65 | 1.65 |
| 3, 6 | 16 x 144 x 256 | 9,338 | 4,964 | 4,964 | 2,653 | 1.88 | 3.52 |
| 10 | 32 x 16 x 64 | 677 | 677 | 677 | 677 | 1.00 | 1.00 |
| 11 | 32 x 144 x 64 | 4,698 | 2,500 | 2,500 | 1,357 | 1.88 | 3.46 |
| 14 | 32 x 288 x 64 | 9,306 | 4,698 | 4,698 | 2,500 | 1.98 | 3.72 |
| 18 | 64 x 32 x 16 | 586 | 357 | 357 | 357 | 1.64 | 1.64 |
| 19 | 64 x 288 x 16 | 4,682 | 2,378 | 2,378 | 1,268 | 1.97 | 3.69 |
| 22 | 64 x 576 x 16 | 9,290 | 4,682 | 4,682 | 2,378 | 1.98 | 3.91 |
| **9 convolutions** | | **50,085** | **26,537** | **26,537** | **15,160** | **1.89** | **3.30** |

Every value equals RedMulE's stand-alone testbench without stalls (the report's "RTL" column),
cycle for cycle: inside MAGIA, with four tiles active, RedMulE sees no memory stalls.
Files: `gemm/gemm_table.md`, `gemm/gemm_cycles.csv`, `gemm/jobs-*.log`.

## 2. The nine whole-network runs, exact plans (Table tab:policies)

Firmware v2 (`v2/firmware/`): the same plans as the in-FMA runs (W8A8 blocks split into 2 to 8
INT16-safe jobs, shift 0), and the same CV32 code: for the integer policies GCC's `mac_part` is
identical to the in-FMA binaries except for the jack_fmt constant. Sample 0. Every run: PASS,
40/40 layer hashes equal to the Python model.

| Policy | Cycles, dual-path | Cycles, in-FMA (2026-12-07) | Difference | vs FP16 | Test Top-1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP16 (all16) | 9,327,479 | 9,401,364 | -0.79% | -- | 87.13% |
| all W4A4 | 11,467,753 | 11,467,753 | 0 | +23% | 83.41% |
| 8444484448 | 13,595,169 | 13,595,169 | 0 | +46% | 86.37% |
| 8448884448 | 14,658,060 | 14,658,060 | 0 | +57% | 86.47% |
| 4848484848 | 15,884,724 | 15,884,724 | 0 | +70% | 83.70% |
| 8488884448 | 16,390,833 | 16,390,833 | 0 | +76% | 86.81% |
| 8448888888 | 16,717,147 | 16,717,147 | 0 | +79% | 87.04% |
| 8888888448 | 18,174,953 | 18,174,953 | 0 | +95% | 86.89% |
| all W8A8 | 20,091,197 | 20,091,197 | 0 | +115% | 87.28% |

All eight integer runs take exactly the in-FMA cycles, at every node: with the same plans, the
dual-path RedMulE's packed jobs cost what the in-FMA unit's did. The FP16 run is 0.79% faster
than E0 because its binary still differs slightly (FP16 builds keep the integer launch in
`mac_part`, whose new jack_fmt constants change GCC's register allocation and scheduling); the
gap is in the CV32's MAC phase (node 3: -20.6k cycles against 9.5k cycles of RedMulE work).

Round 1 (`network/`, firmware with a larger launch function and the FP16 path in every
build) measured -1.3% (FP16) to +9.0% (all W8A8) for the same work: that was CV32 code
generation, see `network/codegen_check.md`. Use the round-2 numbers.

## 3. One RedMulE job per block with the output shift (new firmware mode)

With INT32 sums inside the engine, a W8A8 block needs one job instead of 2 to 8: the output
stage divides by 2^s (s per layer, the smallest shift that cannot saturate) and the core scales
back. This rounds every W8A8 sum to a multiple of 2^s, so the accuracy changes; it was
re-evaluated on all 10,000 test images (the exact pass reproduces the archived score hashes).
Every RTL run: PASS, 40/40 hashes equal to the shifted Python model; the firmware's C model also
passes on the host, and a deliberate rounding error there gives 349 mismatches.

| Policy | Cycles, exact | Cycles, one job | Change | vs FP16 | Jobs/tile | Top-1 exact | Top-1 one job |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all W4A4 | 11,467,753 | 11,400,920 | -0.6% | +22% | 21 / 21 | 83.41% | 83.41% |
| 8444484448 | 13,595,169 | 11,734,286 | -13.7% | +26% | 28 / 21 | 86.37% | 86.24% |
| 8448884448 | 14,658,060 | 12,300,989 | -16.1% | +32% | 32 / 21 | 86.47% | 86.58% |
| 4848484848 | 15,884,724 | 12,542,195 | -21.0% | +34% | 40 / 21 | 83.70% | 83.70% |
| 8488884448 | 16,390,833 | 12,700,609 | -22.5% | +36% | 44 / 21 | 86.81% | 86.78% |
| 8448888888 | 16,717,147 | 12,927,181 | -22.7% | +39% | 43 / 21 | 87.04% | 87.05% |
| 8888888448 | 18,174,953 | 13,205,624 | -27.3% | +42% | 57 / 21 | 86.89% | 86.79% |
| all W8A8 | 20,091,197 | 13,725,367 | -31.7% | +47% | 67 / 21 | 87.28% | 87.28% |

Output shifts (nodes 0, 3, 6, 10, 11, 14, 18, 19, 22, 28) at W8A8: 3 5 5 3 5 6 4 6 7 5; W4A4
needs none, so all-W4A4 runs the same plan in both modes and its -0.6% is the code-generation
difference of the one-job build (5 more instructions in `mac_part`). all-W8A8 drops from 20.1M to
13.7M cycles at unchanged 87.28%; Top-1 moves by at most 0.13 points. FP16 (9.33M) is still the
fastest: the network time is dominated by the CV32's data preparation, not by RedMulE (at most
83k busy cycles per tile in any run). Files: `v2/v2_tables.md`, `outshift/accuracy.json`
(round 1 of these runs: `outshift/network/`).

## Notes

* The SDK's RTL loader (`scripts/s19tomem.rs`) keeps only the data at 0xCC010000-0xCC070000
  (384 KB) and drops the rest without a warning; the FP16 GEMM test therefore runs as two
  programs (`gemm/attempt1-fp16-overflow/` holds the failed first attempt).
* CV32E40P starts with mcycle inhibited, so the GEMM test's `core_cycles` field is 0; the table
  uses the RedMulE monitor.
* Scripts: `../scripts/` (runs; round 2: `launch_v2_runs.sh`, `run_policy_v2.sh`; code checks:
  `codegen_compare.sh`), `../gemm_test/` (GEMM test), `../analysis/` (tables: `v2_table.py`,
  `gemm_table.py`; accuracy: `evaluate_outshift.py`).
