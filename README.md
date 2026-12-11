# ResNet-8 mixed precision on MAGIA: per-layer precision selection and RTL results

Package of 2026-12-09 (Chinese version: `README_CN.md`). It holds two things:

1. **The software that decides each layer's precision.** It runs in two steps: a host-side sensitivity study with BitOPs searches, and a HAQ-style search under a latency budget measured on the RTL.
2. **The current results on the clocked MAGIA RTL with the dual-path RedMulE** (FP16 FMA plus a Jack-style INT4/INT8 unit in every compute element), measured on 2026-12-08:
   - per-tile GEMM cycles of every convolution;
   - the nine whole-network runs;
   - the one-job-per-block mode with the output shift.

The folder layout mirrors the `master_thesis` working tree, so the relative paths inside the scripts still work. Section 4 lists what is not included.

| Folder | What it is |
|---|---|
| `mixed_precision/` | Step 1: host-side per-layer sensitivity (FP16 / FP8 E4M3 / INT8 / INT4), greedy search and HAQ (DDPG) under a BitOPs budget |
| `resnet8_redmule/haq/` | Step 2: HAQ-style DDPG search over W4A4/W8A8 per MAC node, under a latency table measured on the MAGIA RTL; exhaustive check; test-set report |
| `resnet8_redmule/int4/` | The optimized W4A4 weights and bias correction that step 2 reuses for every W4A4 layer |
| `resnet8_baseline/results/official/` | The ResNet-8 ONNX model and the reference input/output used by step 2 and the firmware generator |
| `jack_redmule_hw/clocked/` | From a policy to the firmware: fixture generator, MAGIA firmware (`target/`), RTL run script |
| `jack_redmule_hw/model/` | Bit-exact Python model of the integer unit, used by the fixture generator |
| `jack_redmule_hw/dualpath/` | Dual-path RedMulE results of 2026-12-08: `results/SUMMARY.md`, GEMM test, network runs, firmware copies, analysis scripts |
| `jack_redmule_hw/mixed/results/rtl/` | The earlier in-FMA RTL runs (logs and fixtures), the baseline the dual-path results are compared with |
| `dual_path_redmule_2026-12-08/` | The dual-path RedMulE code (snapshot of 2026-12-08, thesis Appendix B): `hw/` holds the Jack-style unit RTL, bit-exact models, testbench, RedMulE and GVSoC patches, checks and write-ups; `fpga_synth/` holds the Vivado flow and per-variant reports. See its `CONTENTS.md` and `hw/README.md` |

## 1. How each layer's precision is chosen

ResNet-8 has ten MAC nodes: nine convolutions and the final fully connected layer. Their ONNX node indices are 0, 3, 6, 10, 11, 14, 18, 19, 22 and 28. A **policy** gives one format per node:

- in the RTL flow, a policy is written as ten digits in node order, with `4` = W4A4 and `8` = W8A8;
- for example, `8444484448` runs nodes 0, 14 and 28 at W8A8 and the other seven at W4A4;
- `all4`, `all8` and `all16` (RedMulE's FP16 mode) are the uniform policies.

### 1.1 Step 1: per-layer sensitivity and BitOPs searches (`mixed_precision/`)

This step is a host-only PyTorch fake-quantization study of the nine convolutions. The fully connected layer stays FP16. It uses the SDK's FP16 ONNX model (`models/resnet8_fp16.onnx`).

- **Data split:** decisions use 5,000 CIFAR-10 test images, and the other 5,000 are kept for reporting.
- **Sensitivity** (`profiling/sensitivity.py`, `results/layer_sensitivity.md`): one layer is lowered at a time, in FP8 E4M3, INT8 (W8A8) or INT4 (W4A4), with an ablation over weights and activations.
  - conv_0, which sees the raw image, is by far the most sensitive: −20.08 pp at INT4 and −5.18 pp at FP8.
  - INT8 is safe for every layer (each within ±0.10 pp, all nine together −0.12 pp).
  - INT4 losses come mostly from the weights, not the activations.
  - INT8 beats FP8 E4M3 on every sensitive layer.
- **Greedy search** (`search/greedy_search.py`, `results/greedy_search.md`): BitOPs cost, KL ranking, stop at the first budget violation.
  - All-INT8 is lossless at 1/4 of the FP16 BitOPs.
  - INT8 plus W8A4 on conv_5/6/8 reaches about 1/5 at −0.16 pp on the test split.
- **HAQ** (`search/haq_search.py`, `results/haq_search.md`): DDPG with weight and activation bit actions, PTQ reward and a BitOPs budget.
  - In the INT4/INT8 space it matches greedy: the same policy at 0.128 BitOPs, and 5% cheaper at equal accuracy at about 0.20.
  - Allowing any width from 2 to 8 bits gains only +0.34 ± 0.61 pp, so limiting the hardware to 4 and 8 bits costs almost nothing.

Details, in Chinese: `mixed_precision/README.md`. English summary of the sensitivity part: `mixed_precision/SUMMARY_EN.md`.

### 1.2 Step 2: latency-budgeted HAQ on the formats the hardware runs (`resnet8_redmule/haq/`)

This search chose the policies that ran on the RTL.

- **Choice per node:** W4A4 or W8A8 for each of the ten MAC nodes, the two integer formats the integer unit supports. The space has 1,024 policies.
- **Cost:** a per-node latency table measured on the clocked MAGIA RTL from the all-W4A4 and all-W8A8 runs (`build_latency_lut.py`, `results/latency_lut_rtl.json`). Summing the node costs predicts all six measured mixed runs within 0.006%.
- **Search:** HAQ-style DDPG (`search.py`, `cost.py`). One action per node; the budget masks any prefix that cannot be completed within it; the reward is validation Top-1 of quantized inference.
- **Budgets and selection:** budgets at 25%, 50% and 75% of the way from all-W4A4 to all-W8A8, with 3 seeds × 300 episodes each. `select_policies.py` picks on validation only.
- **Quantization:**
  - post-training quantization with a frozen calibration bank;
  - W4A4 layers reuse the optimized W4A4 weights and bias correction from `resnet8_redmule/int4/`;
  - W8A8 layers use per-row max-abs weight scales.
- **Data:** calibration uses the first 100 training images per class, validation the next 100 per class, and test the full 10,000 CIFAR-10 test images, read only for policies already fixed.
- **Exhaustive check:** `exhaustive.py` and `oracle.py` score all 1,024 policies. The DDPG picks rank 2nd of 113, 3rd of 512 and 3rd of 911 feasible policies, within 0.0, 0.3 and 0.1 points of the optimum.

| Budget | DDPG pick | RTL cycles | Test Top-1 |
|---|---|---:|---:|
| (all W4A4) | `4444444444` | 11.47 M | 83.41% |
| 25% | `8444484448` | 13.60 M | 86.37% |
| 50% | `8448884448` | 14.66 M | 86.47% |
| 75% | `8448888888` | 16.72 M | 87.04% |
| (all W8A8) | `8888888888` | 20.09 M | 87.28% |

Node 0 at W8A8 matters most: 320 of the 323 policies above 90% validation use it. Full description: `resnet8_redmule/haq/README.md`.

### 1.3 From a policy to the firmware (`jack_redmule_hw/clocked/`)

`generate_haq_fixture.py --policy <policy>` writes the C fixture for one policy. Per layer, it contains:
- the packed weights;
- the activation cutoffs;
- the per-channel scale, bias and correction;
- the launch plan (K chunks and activation bit planes chosen so that every job's sums fit in INT16);
- the expected per-channel accumulator hashes.

With `--out-shift`, it plans one RedMulE job per block for the dual-path engine's output shift instead. The firmware is `target/haq_mac.h` and `target/main.c`; `run_magia_rtl.sh` builds and runs it on the clocked RTL.

## 2. Results on the clocked MAGIA RTL with the dual-path RedMulE (2026-12-08)

The setup was a 2×2 mesh with four CV32E40P cores (Zfinx), running CIFAR-10 test image 0. Every network run printed PASS, with all 40 per-tile layer hashes equal to the Python model. Full write-up: `jack_redmule_hw/dualpath/results/SUMMARY.md`.

### 2.1 RedMulE GEMM cycles per convolution and tile

All four tiles ran concurrently, with 0 wrong outputs. The cycles equal RedMulE's stand-alone testbench, cycle for cycle.

| Node | GEMM M × K × N | FP16 | FP8 E4M3 | INT8 | INT4 |
|---|---|---:|---:|---:|---:|
| 0 | 16 × 32 × 256 | 2,170 | 1,317 | 1,317 | 1,317 |
| 3, 6 (each) | 16 × 144 × 256 | 9,338 | 4,964 | 4,964 | 2,653 |
| 10 | 32 × 16 × 64 | 677 | 677 | 677 | 677 |
| 11 | 32 × 144 × 64 | 4,698 | 2,500 | 2,500 | 1,357 |
| 14 | 32 × 288 × 64 | 9,306 | 4,698 | 4,698 | 2,500 |
| 18 | 64 × 32 × 16 | 586 | 357 | 357 | 357 |
| 19 | 64 × 288 × 16 | 4,682 | 2,378 | 2,378 | 1,268 |
| 22 | 64 × 576 × 16 | 9,290 | 4,682 | 4,682 | 2,378 |
| **9 convolutions** | | **50,085** | **26,537** | **26,537** | **15,160** |

Over the nine convolutions, INT4 is 3.30× faster than FP16 inside RedMulE, and INT8 and FP8 are 1.89× faster.

### 2.2 Whole network, exact plans (same plans and core code as the in-FMA runs)

| Policy | Cycles, dual-path | Cycles, in-FMA | vs FP16 | Test Top-1 |
|---|---:|---:|---:|---:|
| FP16 (`all16`) | 9,327,479 | 9,401,364 | — | 87.13% |
| all W4A4 | 11,467,753 | identical | +23% | 83.41% |
| `8444484448` | 13,595,169 | identical | +46% | 86.37% |
| `8448884448` | 14,658,060 | identical | +57% | 86.47% |
| `4848484848` | 15,884,724 | identical | +70% | 83.70% |
| `8488884448` | 16,390,833 | identical | +76% | 86.81% |
| `8448888888` | 16,717,147 | identical | +79% | 87.04% |
| `8888888448` | 18,174,953 | identical | +95% | 86.89% |
| all W8A8 | 20,091,197 | identical | +115% | 87.28% |

- **Integer runs:** all eight match the in-FMA cycles exactly, at every node.
- **FP16:** it is 0.79% faster than in-FMA only because GCC generated slightly different core code (register allocation and scheduling), not because of RedMulE.

### 2.3 One RedMulE job per block with the output shift

The dual-path engine keeps INT32 sums inside and can divide its output by 2^s. A W8A8 block then needs one job instead of 2 to 8. Accuracy was re-evaluated on all 10,000 test images.

| Policy | Exact plan | One job per block | Change | Jobs per tile | Top-1, exact → one job |
|---|---:|---:|---:|---:|---|
| all W4A4 | 11,467,753 | 11,400,920 | −0.6% | 21 → 21 | 83.41% → 83.41% |
| `8444484448` | 13,595,169 | 11,734,286 | −13.7% | 28 → 21 | 86.37% → 86.24% |
| `8448884448` | 14,658,060 | 12,300,989 | −16.1% | 32 → 21 | 86.47% → 86.58% |
| `4848484848` | 15,884,724 | 12,542,195 | −21.0% | 40 → 21 | 83.70% → 83.70% |
| `8488884448` | 16,390,833 | 12,700,609 | −22.5% | 44 → 21 | 86.81% → 86.78% |
| `8448888888` | 16,717,147 | 12,927,181 | −22.7% | 43 → 21 | 87.04% → 87.05% |
| `8888888448` | 18,174,953 | 13,205,624 | −27.3% | 57 → 21 | 86.89% → 86.79% |
| all W8A8 | 20,091,197 | 13,725,367 | −31.7% | 67 → 21 | 87.28% → 87.28% |

Top-1 moves by at most 0.13 points across the eight policies.

### 2.4 Why FP16 is still the fastest network

**RedMulE is a tiny share of the time.** It is busy for at most 83k cycles per tile in any run, under 1% of the network time. The rest is the CV32 core preparing data. For node 3 on tile 0:
- FP16: the core's MAC phase takes 1,396,464 cycles, against 9,338 RedMulE cycles;
- W4A4: 1,744,146 cycles, against 2,653.

**The integer path makes the core do more work per element:**
- it quantizes each input with a threshold search;
- it packs 4-bit or 8-bit codes into 16-bit words with a read-modify-write per im2col element;
- W8A8 in the exact plans also needs extra jobs, each accumulated on the core;
- it converts the INT32 sums back to FP32.

**The bottleneck is the firmware, not the integer arithmetic.** The earlier W4A4-only kernel ran the whole network in 7.31 M cycles. Removing the core-side preparation needs:
- integer activations between layers;
- requantization in RedMulE's output stage;
- im2col by DMA or by the streamer.

## 3. Detailed documents

- `mixed_precision/README.md` (Chinese): step 1 in full, including ablations, combined layers and the hardware cost model.
- `mixed_precision/SUMMARY_EN.md`: per-layer sensitivity, in English.
- `mixed_precision/HARDWARE_COST_MODEL.md`, `FP8_DEPLOYMENT_STATUS.md`: the cost model, and the FP8 deployment status on GVSoC.
- `resnet8_redmule/haq/README.md`: step 2, RTL verification, latency table, search and test results.
- `resnet8_redmule/int4/README.md`: the W4A4 weight optimization.
- `jack_redmule_hw/dualpath/results/SUMMARY.md`: dual-path RTL results, with `v2/v2_tables.md` and `network/codegen_check.md`.

## 4. Not included, and how to reproduce

- **CIFAR-10 archive.** Both steps read `tmp/resnet8-cifar-10-verified.tar.gz` (170 MB, MD5 `c32a1d4ab5d03f1284b67883e8d87530`) relative to the package root. `mixed_precision/data/cifar10.py` rebuilds its cache, `cifar10_cache.npz`, from it on first use.
- **Python environments.** `mixed_precision/requirements.txt` lists the packages for step 1. Step 2 pins the BLAS threads to 24 (`resnet8_redmule/haq/blas_threads.py`); the calibration depends on that setting.
- **Hardware trees.** These are not included:
  - the MAGIA RTL tree (MAGIA `34e5023`), the SDK (`20bb60c`) and the Verilator setup, all in WSL;
  - the RedMulE checkout itself: apply `dual_path_redmule_2026-12-08/hw/redmule_patch/` to `pulp-platform/redmule` `7fa9fbe8`;
  - the build outputs and test vectors of `dual_path_redmule_2026-12-08/hw/` (`make vectors` regenerates them).

  In the Vivado logs and reports under `dual_path_redmule_2026-12-08/fpga_synth/runs/`, the Windows user folder and the host name are replaced by `<user>` and `<host>`.

  Some run scripts use absolute WSL paths (`~/master_thesis/...`).
- **Older firmware results.** `jack_redmule_hw/clocked/results/` is not included (17 MB of older runs). The RTL logs used here are in `jack_redmule_hw/mixed/results/rtl/` and `jack_redmule_hw/dualpath/results/`.

## 5. Caveats

- **The two steps use different data splits.** Step 1 decides on 5,000 CIFAR-10 test images. Step 2 decides on 1,000 training images held out from calibration, and reports on the full test set. Step 2's validation Top-1 is therefore 3.7 to 6.2 points above test.
- **PTQ only.** No policy was fine-tuned after quantization.
- **Cycles come from one test image.** Cycle counts depend weakly on the data, by about 2%.
- **The integer cycles describe this firmware on MAGIA.** Core-side data preparation dominates them, so they are not RedMulE's own costs; RedMulE's own costs are in Section 2.1.
- **The one-job mode changes the rounding.** It rounds every W8A8 sum to a multiple of 2^s. Its accuracy was therefore measured separately, in Section 2.3.
