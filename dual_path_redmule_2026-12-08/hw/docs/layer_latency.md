# Same-layer latency: each ResNet-8 convolution in FP16, FP8, INT8 and INT4

Question (Steven, meeting of 2026-12-01): if one layer runs at a lower resolution, is its
latency lower? Measured on 2026-12-01 for RedMulE's GEMM of every ResNet-8 convolution, in
RedMulE's RTL and in GVSoC. The scripts and this note were written with an AI assistant; the
hand check below is there to be recomputed.

## Method

* Shapes: the per-tile GEMM of each convolution in the measured FP16 profile (GVSoC magia_v4,
  2 x 2 tiles; `estimate/int8_estimate.txt`), MAGIA naming M x K x N = output channels x
  reduction length x output columns. Node 6 has node 3's shape; it counts twice in the totals.
* Formats: FP16 (FMA path, one value per 16-bit element), FP8 E4M3 and INT8 (two values per
  element), INT4 (four per element). Same M, K and N in every format, so the same layer.
* RTL: RedMulE's Verilator testbench with the dual-path compute element, no memory stalls
  (`obj_dir_ps00`), `hwpe cycles` of the job. GVSoC: tile 0 of a 2 x 2 MAGIA runs the job
  through the SDK test `test_jack_gemm`; cycles from the RedMulE trace.
* Every run checks all outputs bit for bit against the golden models: 64 runs, all pass.

## Results (cycles of one RedMulE job)

### RTL testbench, no memory stalls

| Node | GEMM M x K x N | FP16 | FP8 E4M3 | INT8 | INT4 | Speedup FP8 / INT8 | Speedup INT4 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 16 x 32 x 256 | 2,170 | 1,317 | 1,317 | 1,317 | 1.65x | 1.65x |
| 3 and 6 | 16 x 144 x 256 | 9,338 | 4,964 | 4,964 | 2,653 | 1.88x | 3.52x |
| 10 | 32 x 16 x 64 | 677 | 677 | 677 | 677 | 1.00x | 1.00x |
| 11 | 32 x 144 x 64 | 4,698 | 2,500 | 2,500 | 1,357 | 1.88x | 3.46x |
| 14 | 32 x 288 x 64 | 9,306 | 4,698 | 4,698 | 2,500 | 1.98x | 3.72x |
| 18 | 64 x 32 x 16 | 586 | 357 | 357 | 357 | 1.64x | 1.64x |
| 19 | 64 x 288 x 16 | 4,682 | 2,378 | 2,378 | 1,268 | 1.97x | 3.69x |
| 22 | 64 x 576 x 16 | 9,290 | 4,682 | 4,682 | 2,378 | 1.98x | 3.91x |
| **9 convolutions** | | **50,085** | **26,537** | **26,537** | **15,160** | **1.89x** | **3.30x** |

### GVSoC, MAGIA tile 0

| Node | GEMM M x K x N | FP16 | FP8 E4M3 | INT8 | INT4 | Speedup FP8 / INT8 | Speedup INT4 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 16 x 32 x 256 | 2,110 | 1,326 | 1,326 | 1,326 | 1.59x | 1.59x |
| 3 and 6 | 16 x 144 x 256 | 9,308 | 4,948 | 4,948 | 2,900 | 1.88x | 3.21x |
| 10 | 32 x 16 x 64 | 686 | 686 | 686 | 686 | 1.00x | 1.00x |
| 11 | 32 x 144 x 64 | 4,684 | 2,500 | 2,500 | 1,476 | 1.87x | 3.17x |
| 14 | 32 x 288 x 64 | 9,292 | 4,684 | 4,684 | 2,500 | 1.98x | 3.72x |
| 18 | 64 x 32 x 16 | 574 | 366 | 366 | 366 | 1.57x | 1.57x |
| 19 | 64 x 288 x 16 | 4,676 | 2,372 | 2,372 | 1,276 | 1.97x | 3.66x |
| 22 | 64 x 576 x 16 | 9,284 | 4,676 | 4,676 | 2,372 | 1.99x | 3.91x |
| **9 convolutions** | | **49,922** | **26,506** | **26,506** | **15,802** | **1.88x** | **3.16x** |

## What it shows

1. **Lower resolution, lower latency, on the same layer.** With a reduction of 144 values or
   more, FP8 and INT8 run 1.87x to 1.99x faster than FP16 and INT4 3.2x to 3.9x faster. Over
   the nine convolutions RedMulE's time drops 1.89x (8-bit) and 3.30x (INT4) in the RTL, 1.88x
   and 3.16x in GVSoC.
2. **FP8 and INT8 take the same cycles in every layer**, with different data: both put two
   values in a 16-bit element, and the cycles follow the number of elements.
3. **Short reductions gain less.** RedMulE runs a reduction of at most 8 elements as 16
   (`MinimumSizeN = 2 * Height` in `redmule_tiler.sv`). Node 10 (16 values) gains nothing in
   any format; nodes 0 and 18 (32 values) gain about 1.6x in 8-bit, and INT4 adds nothing. This
   is a scheduling question: such layers would need the packing along another dimension, or a
   smaller minimum.
4. **INT4 stays below 4x** because part of each job does not shrink: setup, pipeline fill and
   drain (74 cycles in node 22, more in the jobs with many tiles).
5. **RTL and GVSoC agree** within 3% per job in FP16 and 8-bit; in INT4 GVSoC is up to 9%
   slower (node 3: 2,900 against 2,653), so its timing model is an approximation there.
   GVSoC's FP16 cycles equal the RedMulE cycles of the ResNet-8 profile in all eight shapes,
   so these jobs are the network's jobs.
6. **Against the analytical estimate** (`int8_estimate.md`), GVSoC's packed jobs are equal or
   slower: up to 248 cycles per job in 8-bit and 504 in INT4. RedMulE's total for the nine
   convolutions is 26,506 (INT8) and 15,802 (INT4) cycles, against 25,602 and 14,082 estimated.

## Hand check (node 22, RTL)

64 x 576 x 16 = 589,824 multiply-adds; at 64 per cycle that is 9,216 cycles. FP16 measures
9,290, so the job's fixed part is 74 cycles. INT8 packs two values per element, so the work is
9,216 / 2 = 4,608 cycles: 4,608 + 74 = 4,682, the measured value. INT4: 9,216 / 4 = 2,304, and
2,304 + 74 = 2,378, also the measured value.

## Limits

* This is RedMulE's time for the GEMM only. On MAGIA the whole convolution also includes the
  DMA (25% of the convolution time in the FP16 profile) and Spatz's im2col, packing and launch
  (66%); they only shrink when the data move as 8 bits (`int8_estimate.md`). Running ResNet-8 itself with packed
  formats needs the software changes listed in `gvsoc_packed_formats.md`.
* RTL without memory stalls: real memory contention adds cycles in every format.

## Reproduce

```bash
cd ~/thesis/hw
scripts/layer_latency_rtl.sh             # 32 RTL runs, about 5 minutes
gvsoc_port/layer_latency_gvsoc.sh        # 32 GVSoC jobs, about 30 seconds
python3 scripts/layer_latency_table.py   # the tables above, plus the checks of points 5 and 6
```

The GVSoC script writes its own `test.h` and puts the regular one (`gen_sdk_test.py`) back
afterwards. Raw results: `build/layer_latency/` (`rtl.csv`, `gvsoc_run.txt`, `gvsoc_run.log`).
