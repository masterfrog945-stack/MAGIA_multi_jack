# HAQ-style W4A4/W8A8 mixed precision for ResNet-8 on a multi-precision RedMulE

Each of ResNet-8's ten Conv/Gemm nodes runs as W4A4 or W8A8 on one RedMulE. The RTL was
extended so that a register field selects the integer format for each job. A HAQ-style
DDPG agent picks the per-layer formats under a latency budget. The budget comes from a
cycle table measured on the clocked MAGIA RTL.

**Results.** Eight integer policies, including the three DDPG picks, and the FP16 mode run
bit-exactly on the MAGIA RTL: on all four tiles, every layer's INT32 accumulators hash to the
same values as in the Python model. Adding the per-node costs predicts the measured network
latency of all six mixed policies to within 0.006% (at most 920 cycles). Under a latency
budget, mixed precision keeps most of the W8A8 accuracy at much lower latency. On the
CIFAR-10 test set:

| Policy (nodes 0…28) | How it was chosen | Cycles (M) | vs all-W8A8 | Test Top-1 |
|---|---|---:|---:|---:|
| `4444444444` | all W4A4 | 11.47 | −43% | 83.41% |
| `8444484448` | DDPG, budget 25% of the W4A4→W8A8 gap | 13.60 | −32% | 86.37% |
| `8448884448` | DDPG, budget 50% | 14.66 | −27% | 86.47% |
| `8448888888` | DDPG, budget 75% | 16.72 | −17% | 87.04% |
| `8888888888` | all W8A8 | 20.09 | — | 87.28% |

All cycles in this table are measured on the clocked RTL (7 Dec for the three DDPG picks).
At 68% of the all-W8A8 latency, the 25%-budget policy recovers 2.96 of the 3.87 points
that all-W4A4 loses. Over 300 episodes per seed, DDPG evaluates 22 to 66 distinct
policies. Its best seed per budget ranks 2nd of 113, 3rd of 512 and 3rd of 911 feasible
policies on validation, within 0.0, 0.3 and 0.1 points of the exhaustive optimum.

![Validation Top-1 vs predicted MAGIA cycles](results/pareto_latency.png)

## What is in place

| Piece | Location | Status |
|---|---|---|
| RedMulE RTL with a per-job integer mode | `jack_redmule_hw/mixed/redmule-mixed.patch`, `install.py` | Unit testbench PASS (Verilator 5.052) |
| Per-layer W4A4/W8A8 firmware for MAGIA | `jack_redmule_hw/clocked/target/haq_mac.h` | Bit-exact against the Python model, every layer |
| Fixture generator for any policy | `jack_redmule_hw/clocked/generate_haq_fixture.py` | `all4`, `all8` or ten digits such as `8488884448` |
| Quantized evaluator (PTQ, frozen calibration) | `quant.py` | All-W4A4 reproduces the archived 83.41% scores exactly |
| DDPG search under a resource budget | `search.py`, `cost.py` | Bytes or a measured latency table |
| Latency table from MAGIA RTL | `build_latency_lut.py`, `results/latency_lut_rtl.json` | From all-W4A4/all-W8A8 runs; six mixed runs predicted within 0.006% |
| Per-budget selection | `select_policies.py`, `results/latency_search/` | 3 budgets × 3 seeds, picked on validation only |
| Exhaustive check and test-set report | `exhaustive.py`, `oracle.py`, `evaluate_test.py` | All 1,024 policies on validation |

### RTL: one mode field, two integer formats

The patch adds `integer_mode` to `MCNFIG1[28:27]` of RedMulE 2.2.0 (commit `7fa9fbe8`):
0 is the unchanged FP16 datapath, 1 is W4A4 and 2 is W8A8. The field follows the job
through the register file, instruction decoder, tiler and scheduler to every FMA. Inside
the FMA, the mode is registered alongside the operands, so it survives stalls and flushes.
When the mode is 1 or 2 and the operation is FMADD, `jack_int_unit` computes the packed
dot product. W4A4 has four lanes per 16-bit word and W8A8 has two. Activations are
unsigned and weights are signed. The result enters the existing special-result bypass,
which reuses the FMA's own pipeline handshakes. The partial sum leaves the array through
the 16-bit transport, so the firmware must keep each job's sums within signed INT16.

`jack_redmule_hw/mixed/tb_mixed_redmule.sv` drives the real `redmule_regif` and a
pipelined `redmule_fma`. It switches FP16, W4A4 and W8A8 between jobs and checks signed
accumulation, stall and flush
(`jack_redmule_hw/mixed/results/tb_mixed_redmule_verilator.log`).

### Firmware: bounded INT16 jobs, INT32 sums on the core

`haq_mac.h` replaces the W4A4-only MAC kernel. For each layer, the fixture supplies the
mode, packed weights, binary32 activation cutoffs, scales, bias and correction. Each hart
(one per tile) owns a band of output rows. For its band it:

1. copies the cutoffs to L1 and quantizes each input value in its receptive field once,
   into a zero-padded code plane in L1, using a binary search over the cutoffs;
2. processes up to 64 output positions at a time and packs the RedMulE activation
   operand from the code plane through precomputed offsets, with no division or
   quantization in the per-element loops;
3. splits K into word chunks (`ends`) and the activation code into bit planes
   (`plane_bits`), chosen offline so that every job's positive and negative weight sums,
   times the largest plane value, stay within signed INT16;
4. launches one RedMulE job per chunk and plane with `MCNFIG1.integer_mode` set, then adds
   the INT16 results, shifted by plane, into INT32 on the core;
5. converts to FP32 with the per-channel scale, bias and correction, the same as the
   Python model.

The generator picks, per layer, the plan with the fewest launches. All W4A4 layers need one
launch per block. W8A8 layers need 2 to 8 launches per block, which is why W8A8 costs much
more time on this hardware than its 2x packing alone suggests.

Every layer hashes its INT32 accumulators per output channel (FNV-1a) and compares the hash
with the Python model's. A run reports `bad=0` for every node only if every accumulator
matches. Before the network, `accelerator_check` switches the mode 4 → 8 → 4 on the same
buffers and checks results that differ between the two modes.

The native build (`gcc -DHAQ_MIXED=1 -DHAQ_HARTS=4 main.c`) runs each tile's share in
turn and checks the same per-tile hashes, so the four-tile split is verified on the host
before an RTL run. With `HAQ_SELFTEST=ON`, the firmware instead checks RedMulE's integer
modes on the network's job shapes against an exact reference on the core
(`jack_redmule_hw/mixed/results/haq_selftest_rtl.log`).

### RTL bring-up findings

Three problems surfaced on the clocked MAGIA RTL and are fixed in this flow. Each one
also affects other MAGIA experiments.

1. **CV32E40P `fsub.s` is wrong on this MAGIA build.** With the FPU in Zfinx mode
   (MAGIA `34e5023`), `fsub.s` returns `0x80800001` for every operand pair. `fadd.s`,
   `fmul.s` and `fsgnjn.s` are correct. BatchNorm computes `x - mean`, so every BatchNorm
   output became `beta`, and the network collapsed to uniform 0.1 scores, even though
   node 0 passed its hash check. `main.c` now subtracts with `sub_f32()`: it flips the
   sign bit in the integer register and adds, which IEEE 754 defines as the same
   operation. An empty `asm` statement stops GCC from folding the addition back into
   `fsub.s`. The firmware contains no `fsub.s` (checked with `objdump`). A run that
   checks only the final scores can miss this fault; per-layer hashes catch it.
2. **The vendored CV32E40P tracer leaks memory under Verilator.** Its retire loop stalls
   at an early load, and its queue then grows by about 3 KB per cycle. The 37 ms W4A4
   baseline allocated 21.9 GB. `jack_redmule_hw/clocked/bound_tracer_queue.py` caps the
   queue at 64 entries in the isolated RTL tree. The tracer only monitors, so cycle counts
   are unchanged. Simulator memory now stays below 100 MB per run.
3. **Software overhead dominated the first firmware.** Version 1 re-quantized every
   im2col element (9 times per input value for 3×3 kernels), with two divisions and four
   L2 cutoff loads each. Version 2 quantizes each input once. Version 3 also keeps the
   cutoffs and per-channel constants out of L2 in the inner loops. Measured all-W4A4
   network intervals: v2 14.90 M cycles, v3 11.21 M cycles; v1 did not finish within
   150 ms of simulated time. These three runs still had the `fsub.s` fault. The final
   firmware (v3 with `sub_f32`) takes 11.47 M cycles with correct results. The earlier
   W4A4-only kernel took 7.31 M cycles. It launched one RedMulE job per layer and tile,
   and had no hash checks or per-layer mode logic. The remaining gap is core-side
   quantization and packing. The latency table includes it in each node's measured cost,
   so the search optimizes for the firmware as it actually runs.

### Search

`search.py` follows HAQ (Wang et al., CVPR 2019) with the two formats this hardware runs.

- The DDPG actor emits one continuous action per MAC node. The action is mapped to W4A4 or
  W8A8.
- The budget masks any prefix that has no completion within budget. This replaces HAQ's
  sequential bit-width decrease.
- The reward is validation Top-1 from actual quantized inference, relative to all-W4A4.
- The four best searched policies are re-scored on the full validation split, and the
  winner is the most accurate, then the cheapest.

Quantization is PTQ with a frozen calibration bank, with no fine-tuning per policy.
W4A4 layers reuse the archived optimized W4A4 weights and bias correction. W8A8 layers use
per-row max-abs weight scales. Calibration uses the first 100 training images per class,
and validation uses the next 100 per class. The CIFAR-10 test set is only read for
policies that the search has already fixed.

## RTL verification

Eight integer policies ran the complete network on the clocked MAGIA RTL, plus the FP16 mode (E0). The setup was a 2×2 mesh,
four CV32E40P cores with Zfinx, the mixed RedMulE, Verilator 5.052 and CIFAR-10 test
image 0. Every run printed
`JACK_RESULT predicted=3 expected=3 mismatches=0 status=PASS`, and all 40 per-tile node
hashes (10 nodes × 4 tiles) matched the Python model. The logs are in
`jack_redmule_hw/mixed/results/rtl/`.

| Policy (nodes 0…28) | Network cycles (hart 0) | RTL interval | Result |
|---|---:|---:|---|
| `4444444444` all W4A4 | 11,467,803 | 11,467,753 | PASS, 40/40 hashes |
| `8444484448` DDPG 25% (7 Dec) | 13,595,219 | 13,595,169 | PASS, 40/40 hashes |
| `8448884448` DDPG 50% (7 Dec) | 14,658,111 | 14,658,060 | PASS, 40/40 hashes |
| `4848484848` | 15,884,774 | 15,884,724 | PASS, 40/40 hashes |
| `8488884448` | 16,390,883 | 16,390,833 | PASS, 40/40 hashes |
| `8448888888` DDPG 75% (7 Dec) | 16,717,197 | 16,717,147 | PASS, 40/40 hashes |
| `8888888448` | 18,175,004 | 18,174,953 | PASS, 40/40 hashes |
| `8888888888` all W8A8 | 20,091,248 | 20,091,197 | PASS, 40/40 hashes |
| `all16` RedMulE FP16 mode (E0, 7 Dec) | — | 9,401,364 | PASS, 40/40 hashes |

The three DDPG picks were rebuilt from a snapshot of the 30 November firmware
(`~/master_thesis/haqv3f-snap-20261207`), byte for byte identical to the binary of the other
integer runs; logs `haqv3f-<policy>-s0.log` and status files in `haqpicks/`. Wall time
1.8–2.2 h each.

E0, FP16 on the same firmware, simulator binary and image: 9.40 M cycles, fewer than every
integer policy (all-W4A4 +22%, all-W8A8 2.14×); Top-1 of the FP16 arithmetic 87.13%
(`results/test_accuracy_fp16.json`). Non-MAC operations take 2.32 M cycles in every run; the
MAC layers take 7.08 M (FP16), 9.14 M (W4A4) and 17.77 M (W8A8) because the control core's
quantization, packing and K chunking dominate. Per-layer table: `python -B compare_fp16_rtl.py`
(`results/fp16_vs_int_rtl.json`). The FP16 self-test (9 job shapes, `HAQ_SWEEP16`) matched
`fp16_model.py` bit for bit; hashes in `jack_redmule_hw/mixed/results/rtl/fp16/`.

The RedMulE self-test passed all 18 job shapes on RTL: W4A4 and W8A8, M up to 64,
K up to 144 words, N up to 64.

## Latency table

A node's cost is hart 0's cycle count from entering `mac()` to leaving the closing
tile barrier, which is the slowest tile's critical path. Each node quantizes its own FP32
input, so a node's cost depends only on its own mode: there are no format-conversion
edges. Everything outside the ten MAC nodes (BatchNorm, ReLU, Add, pooling, softmax and
the barriers between them) is a fixed cost. `build_latency_lut.py` reads the two uniform
runs and writes `results/latency_lut_rtl.json`.

| Node | Shape (C_in→C_out, k, stride, H_out) | W4A4 cycles | W8A8 cycles | Ratio | W8A8 launches per block |
|---:|---|---:|---:|---:|---:|
| 0 | 3→16, 3×3, 1, 32 | 594,029 | 932,780 | 1.57 | 2 (2 planes) |
| 3 | 16→16, 3×3, 1, 32 | 1,904,547 | 3,545,236 | 1.86 | 4 (2 planes × 2 K chunks) |
| 6 | 16→16, 3×3, 1, 32 | 1,904,769 | 3,637,396 | 1.91 | 4 (2 × 2) |
| 10 | 16→32, 1×1 shortcut, 2, 16 | 683,787 | 991,460 | 1.45 | 2 (2 planes) |
| 11 | 16→32, 3×3, 2, 16 | 1,065,603 | 1,821,274 | 1.71 | 4 (2 × 2) |
| 14 | 32→32, 3×3, 1, 16 | 1,087,603 | 2,852,384 | 2.62 | 4 (4 planes) |
| 18 | 32→64, 1×1 shortcut, 2, 8 | 324,865 | 467,955 | 1.44 | 2 (2 planes) |
| 19 | 32→64, 3×3, 2, 8 | 689,022 | 1,369,075 | 1.99 | 4 (4 planes) |
| 22 | 64→64, 3×3, 1, 8 | 844,945 | 2,081,662 | 2.46 | 8 (4 × 2) |
| 28 | Gemm 64→10 | 44,085 | 67,847 | 1.54 | 2 (2 planes) |
| fixed | non-MAC nodes and barriers | 2,324,548 | 2,324,179 | | |

Every W4A4 node needs one launch per block. Every W8A8 node needs at least two 4-bit
activation planes, because the two 8-bit products in one word can already exceed INT16.
Nodes with larger weight sums need four 2-bit planes, and nodes with long K need two
chunks. The extra launches, and the packing done on the core for each of them, set the
W8A8/W4A4 ratio.

**Additivity check.** The table predicts all six mixed runs to within 0.006%:
`8888888448` 18,174,663 predicted vs 18,175,004 measured (−0.002%);
`8488884448` 16,390,884 vs 16,390,883 (0.000%); `4848484848` 15,884,577 vs 15,884,774
(−0.001%); and, run after the search, the DDPG picks `8444484448` 13,594,913 vs 13,595,219
(−0.002%), `8448884448` 14,658,257 vs 14,658,111 (+0.001%) and `8448888888` 16,718,117 vs
16,717,197 (+0.006%). The fixed cost is the same in both uniform runs to within 369 cycles.

**Data dependence.** The cutoff search branches on the data, so cycle counts depend
weakly on the image. An earlier run with corrupted activations (the `fsub.s` fault
above) was about 2% faster on every node. The table uses one real test image.

## Latency-budgeted search

The budgets are 25%, 50% and 75% of the way from all-W4A4 (11.47 M cycles) to all-W8A8
(20.09 M cycles). For each budget, `search.py` runs 300 episodes (30 of them random warm-up)
with seeds 2026, 2027 and 2028, and scores each policy on 1,000 validation images.
`select_policies.py` keeps the seed winner with the best validation Top-1, breaking ties
by fewer cycles. Because the space has only 1,024 policies, `exhaustive.py` scores all of
them, and `oracle.py` ranks each pick against the best policy that fits the budget.

| Budget | DDPG pick | Cycles (M) | Validation | Rank among feasible | Exhaustive best | Cycles (M) | Validation |
|---|---|---:|---:|---:|---|---:|---:|
| 25% (13.62 M) | `8444484448` | 13.59 | 91.3% | 2 / 113 | `8444848448` | 12.73 | 91.3% |
| 50% (15.78 M) | `8448884448` | 14.66 | 92.4% | 3 / 512 | `8448888448` | 14.80 | 92.7% |
| 75% (17.94 M) | `8448888888` | 16.72 | 92.8% | 3 / 911 | `8488884448` | 16.39 | 92.9% |

Cycles in this table are the latency table's predictions, which the search used; the
measured RTL cycles of the three picks are 13.60, 14.66 and 16.72 M (section RTL verification).
Single seeds are less reliable: the nine runs rank between 2nd and 23rd, up to 1.1 points
below the optimum (`results/latency_search/oracle_comparison.json`). The actor converges
quickly and evaluates only 22 to 66 distinct policies per run.

Byte budget, for comparison: the first search (Codex, 80 episodes, 100 samples per policy,
59,520-byte budget) chose `8888888448`. It ranks 27th of 480 feasible policies, 1.3 points
below the exhaustive best, `8488884448` (`results/policy_oracle_bytes.json`,
`results/pareto_bytes.png`). Weight bytes rank the layers differently from latency. Because of
padding, W8A8 at nodes 0, 10 and 18 costs no extra bytes but 0.34 M, 0.31 M and 0.14 M
extra cycles. W8A8 at nodes 3 and 6 costs only 1 kB each but about 1.7 M cycles each.

## Test-set results

The policies below were fixed on validation images before `evaluate_test.py` read the
test labels (`results/test_accuracy_latency.json`; 10,000 CIFAR-10 test images).

| Policy | Source | Cycles (M) | Validation | Test Top-1 |
|---|---|---:|---:|---:|
| `4444444444` | all W4A4 (archived 83.41%, scores identical) | 11.47 | 88.6% | 83.41% |
| `8444848448` | exhaustive, 25% budget | 12.73 | 91.3% | 86.00% |
| `8444484448` | DDPG, 25% budget | 13.59 | 91.3% | 86.37% |
| `8448884448` | DDPG, 50% budget | 14.66 | 92.4% | 86.47% |
| `8448888448` | exhaustive, 50% budget | 14.80 | 92.7% | 86.47% |
| `4848484848` | alternating, RTL check only | 15.88 | 87.4% | 83.70% |
| `8488884448` | exhaustive, 75% budget; best on validation overall | 16.39 | 92.9% | 86.81% |
| `8448888888` | DDPG, 75% budget | 16.72 | 92.8% | 87.04% |
| `8888888448` | byte-budget search (first run) | 18.17 | 91.6% | 86.89% |
| `8888888888` | all W8A8 | 20.09 | 92.2% | 87.28% |

Node 0 at W8A8 matters most: 320 of the 323 policies above 90% validation use it. Its input is the
raw image, which loses most at 4 bits. `4848484848` keeps node 0 at W4A4 and gains only
0.29 points over all-W4A4 at 39% more latency.

## Limitations

- **Validation images were seen in training.** The validation split is held out from
  calibration but comes from the CIFAR-10 training set, so validation Top-1 is 3.7 to
  6.2 points above test Top-1. With 1,000 images, differences below about 1 point are noise.
  The test ranking of near-tied policies differs from their validation ranking.
- **PTQ only.** The search uses a frozen calibration bank and no fine-tuning, so each
  policy has the accuracy of post-training quantization. HAQ itself fine-tunes briefly
  after the search.
- **Two formats.** The firmware runs W4A4 or W8A8 per layer. FP16 per layer, and mixed
  weight and activation widths (such as W4A8), exist in the evaluator but not in the
  integer firmware.
- **One image for timing.** Cycle counts depend weakly on the data (about 2%; see above).
  The table comes from CIFAR-10 test image 0.
- **Firmware overhead.** Core-side quantization and packing dominate each node's cost.
  The W8A8/W4A4 ratios (1.4 to 2.6) describe this firmware on MAGIA. A DMA-based or
  vectorized packer would move the ratios closer to RedMulE's own costs: W8A8 carries
  half as many values per word and needs 2 to 8 launches per block.
- **Calibration depends on the BLAS thread count.** W8A8 activation ranges come from an
  FP32 forward pass, and its sums change in the last bits with the OpenBLAS thread
  count. `blas_threads.py` pins 24 threads before NumPy loads. Every artifact here,
  including the RTL fixtures (byte-identical when regenerated), uses that setting.
  Superseded results from mixed thread counts are in `results/superseded/`.

## Reproduce

WSL Ubuntu 24.04, `source ~/master_thesis/env.sh`. RTL work dir:
`~/master_thesis/haq-redmule-integration-20261129` (MAGIA `34e5023`, SDK `20bb60c`).

```bash
c=/mnt/c/Users/17961/Desktop/joy/master_thesis/jack_redmule_hw/clocked
w=~/master_thesis/haq-redmule-integration-20261129
bash $c/run_magia_rtl.sh prepare $w
JACK_RTL_MODE=mixed bash $c/run_magia_rtl.sh build-rtl $w   # RedMulE patch, timing monitor, tracer cap
# One policy (all4, all8 or ten digits); keep one wsl.exe attached for the whole run.
export JACK_VARIANT=haq-all4 HAQ_POLICY=all4 JACK_SAMPLE=0 JACK_ZFINX=ON MAGIA_RTL_FAST_BOOT=1
bash $c/run_magia_rtl.sh build-app $w && bash $c/run_magia_rtl.sh run $w   # about 1.5 h
# RedMulE integer self-test: same, with HAQ_SELFTEST=ON (prints HAQ_SWEEP lines)
# FP16 baseline (E0) on the same firmware: HAQ_POLICY=all16 (RedMulE FP16 mode); with
# HAQ_SELFTEST=ON it also prints HAQ_SWEEP16 lines, compare with
# `python -B $c/fp16_model.py selftest`. Top-1 of the FP16 firmware arithmetic:
# python -B $c/fp16_model.py evaluate results/test_accuracy_fp16.json   # about 10 min

cd /mnt/c/Users/17961/Desktop/joy/master_thesis/resnet8_redmule/haq
r=../../jack_redmule_hw/mixed/results/rtl
python -B build_latency_lut.py $r/haqv3f-all4-s0.log $r/haqv3f-all8-s0.log \
    --validate $r/haqv3f-{8888888448,8488884448,4848484848}-s0.log \
    --platform "MAGIA 2x2 RTL ..." --output results/latency_lut_rtl.json
python -B exhaustive.py --output results/exhaustive_validation.json          # about 30 min
python -B search.py --latency-table results/latency_lut_rtl.json --budget 13623572 \
    --episodes 300 --warmup 30 --seed 2027 --search-samples 1000 \
    --output results/latency_search/b25_s2027.json                          # about 1 min
python -B select_policies.py
python -B evaluate_test.py all4 all8 8444484448 ... --output results/test_accuracy_latency.json
python plot_pareto.py --latency-table results/latency_lut_rtl.json \
    --searched results/latency_search/b25_s2027.json ... --output results/pareto_latency.png
```

Native check of the firmware against the Python model, for one tile or four:

```bash
python -B $c/generate_haq_fixture.py /tmp/f/resnet8_fixture.h --policy 8448884448 --sample 0
gcc -O2 -std=gnu11 -DHAQ_MIXED=1 -DHAQ_HARTS=4 -I/tmp/f -I$c/target $c/target/main.c -o /tmp/f/haq -lm
/tmp/f/haq | grep -E "JACK_RESULT|bad=[1-9]"
```
