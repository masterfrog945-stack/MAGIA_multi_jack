# Hardware track: Jack-style MAC unit for RedMulE on MAGIA

A reproduction of the Jack Unit (Noh et al., ISLPED 2025) as one unit with four modes on
the same 16 small (4-bit) multipliers: INT8, INT4, FP8 E4M3 and FP8 E5M2. It is verified
on its own, and it now sits inside every compute element of RedMulE next to the FP16 FMA:
RedMulE runs packed FP8 (two per 16-bit element, FP16 partial sums), INT8 (two per element)
and INT4 (four per element) GEMMs bit-exactly in its own Verilator testbench. Integer modes
keep INT32 partial sums inside the engine and leave it through a shift-and-saturate stage
to INT16 (option B, step 1; `docs/redmule_integration.md`). GVSoC's RedMulE model (MAGIA
`magia_v4`) runs the same packed formats with the same results
(`docs/gvsoc_packed_formats.md`). Not yet in the MAGIA RTL or the ResNet-8 kernels, not
synthesized. The model, RTL, tests and estimate were written with an AI assistant and still
need our own recomputation.

| Path | What it is |
| --- | --- |
| `model/jack_int_model.py` | Bit-exact model of the integer modes (INT8 x4 / INT4 x16 products, INT32 accumulate) |
| `model/jack_fp8_model.py` | Bit-exact model of the FP8 modes (16 products + FP16 partial sum, one rounding); `jack_unit_any` covers all four modes |
| `model/fp_reference.py` | Independent exact reference for FP8 (fractions, exact rounding) |
| `model/check_and_vectors.py` | Integer checks; writes the RTL test vectors for all four modes |
| `model/check_fp8.py` | FP8 model against the exact reference |
| `model/crosscheck_fp16_rounding.py` | The reference's FP16 rounding against NumPy (needs a Python with NumPy) |
| `model/fp8_window_study.py` | Accuracy of narrower FP8 alignment windows |
| `rtl/jack_unit.sv` | SystemVerilog unit, four modes, parameter `FP_W` (alignment window, 42 bits) |
| `tb/tb_jack_unit.cpp` | Verilator testbench replaying the vectors |
| `redmule/` | RedMulE at `7fa9fbe8` (the revision MAGIA pins) with our patch applied, and its standalone Verilator testbench |
| `redmule_patch/0001-dual-path-jack-unit.patch` | All our RedMulE changes (dual-path compute element, 32-bit partial sums, output stage, register fields, software), against `7fa9fbe8` |
| `model/redmule_packed_golden.py` | Golden data for packed FP8 / INT8 / INT4 GEMMs on RedMulE, cross-checked independently |
| `scripts/run_redmule_test.sh` | One RedMulE GEMM test, FP16 or packed FP8 / INT8 / INT4: golden data, test program, RTL run |
| `scripts/redmule_suite.sh` | Regression: FP16, FP8, INT8 and INT4 shapes, negative controls |
| `scripts/redmule_matmul_repro.sh` | Reproduces RedMulE's own MATMUL assertion (an upstream bug, not ours) |
| `scripts/regen_redmule_regif.sh` | Regenerates RedMulE's register file from its RDL (PeakRDL 1.3.1 via uvx) |
| `docs/redmule_integration.md` | The dual-path compute element: what changed, data layout, hand examples, results |
| `docs/redmule_suite_results.md` | Per-test tables of the RedMulE regression |
| `docs/fp8_mode.md` | FP8 modes: rules, hand example, checks, window study |
| `docs/redmule_datapath.md` | Map of RedMulE's datapath and where the unit plugs in |
| `estimate/int8_estimate.py`, `docs/int8_estimate.md` | ResNet-8 estimate for the packed formats, from the measured FP16 profile and the measured packed throughput |
| `gvsoc_patch/` | GVSoC RedMulE model with the packed formats (`0001`), and the MAGIA SDK test `test_jack_gemm` (`0002`) |
| `gvsoc_port/` | Checks of the GVSoC model: the C++ port against the Python models, the SDK test, the ResNet-8 FP16 A/B run |
| `docs/gvsoc_packed_formats.md` | The GVSoC model change, its checks, and how a kernel requests a packed format |
| `scripts/layer_latency_rtl.sh`, `gvsoc_port/gen_layer_test.py`, `gvsoc_port/layer_latency_gvsoc.sh`, `scripts/layer_latency_table.py` | Same-layer latency: every ResNet-8 convolution GEMM in FP16, FP8, INT8 and INT4, in the RTL and in GVSoC |
| `docs/layer_latency.md` | Its results |
| `docs/fpga_synthesis.md` | Vivado results on the Zynq-7020 (the setup and scripts are in `C:\Users\<user>\thesis_synth` on Windows) |

The INT8/INT4-only version (`jack_int_unit.sv`) is kept in `~/thesis/hw_backup_int_only_2026-11-30.tar.gz`.

## Reproduce

```bash
cd ~/thesis/hw
make check   # integer exhaustive checks + FP8 model against the exact reference (about 1 minute)
make lint    # Verilator lint, all warnings
make sim     # RTL against all vectors: expects "0 mismatches"
make study   # FP8 alignment-window accuracy table
scripts/run_redmule_test.sh 24 16 16 FP16           # RedMulE FP16 GEMM: "[TB] - Success!"
scripts/run_redmule_test.sh 24 32 16 E4M3x2         # packed FP8 GEMM on the Jack-style unit
DATA=hand scripts/run_redmule_test.sh 1 4 1 E4M3x2  # hand example 1: Z = 0x46FC
DATA=hand scripts/run_redmule_test.sh 1 4 1 INT8x2  # hand example 2: Z = -114 (0xFF8E)
XS=0 scripts/run_redmule_test.sh 24 64 16 INT4x4    # packed INT4, unsigned X, signed W
scripts/redmule_suite.sh                            # all RedMulE tests (about 10 minutes)
python3 estimate/int8_estimate.py
gvsoc_port/check_port.sh                            # GVSoC model's C++ port vs the Python models
gvsoc_port/run_sdk_test.sh                          # packed GEMMs on GVSoC (MAGIA 2 x 2)
scripts/layer_latency_rtl.sh                        # ResNet-8 conv GEMMs per format, RTL (5 min)
gvsoc_port/layer_latency_gvsoc.sh                   # the same in GVSoC
python3 scripts/layer_latency_table.py              # their tables
```

The RedMulE scripts need the RedMulE Verilator model built once
(`cd redmule && make hw-build target=verilator Bender=bender`) and the golden-model venv
in `redmule/golden-model/venv` (numpy and CPU PyTorch).

## Setting up from a zip

A zip of this folder leaves out the RedMulE clone (with its PyTorch venv it is several GB),
the build folder and the vector file; all are recreated by the steps below.

1. The unit (needs Python 3, Verilator 5, g++, make): `make check lint sim` regenerates the
   vectors and runs everything.
2. ResNet-8 estimate (Python 3 only): `python3 estimate/int8_estimate.py`. It reads
   `estimate/baseline_nodes.csv`, a copy of `resnet8_redmule/results/allconv-timing/nodes.csv`.
3. RedMulE testbench (needs bender and a riscv32-unknown-elf GCC on PATH):
   ```bash
   git clone https://github.com/pulp-platform/redmule.git redmule
   cd redmule && git checkout 7fa9fbe8a29e8572810ae12b92c19749045ac860
   git apply ../redmule_patch/0001-dual-path-jack-unit.patch   # our changes
   make hw-build target=verilator Bender=bender
   python3.12 -m venv golden-model/venv
   golden-model/venv/bin/pip install numpy prettytable pyyaml junit-xml
   golden-model/venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
   cd .. && bash scripts/run_redmule_test.sh 24 16 16 FP16
   ```

## Results so far

* Integer modes: the model matches ordinary integer arithmetic on every INT8 and INT4
  operand pair (1,048,576 + 16,384 cases), 200,000 random words and a chained K = 576 case.
* FP8 modes: the model matches the exact reference on 604,288 E4M3 and 604,288 E5M2 cases;
  the reference's FP16 rounding matches NumPy on 231,743 cases.
* RTL: 0 mismatches on 603,250 vectors (156,724 INT8, 42,172 INT4, 202,072 FP8 E4M3,
  202,282 FP8 E5M2). Broken copies are caught: one shift in INT8 (153,546 mismatches in the
  INT-only version), ties not to even (3,885), FP alignment off by one bit (282,006).
* FP8 window: on network-like data E4M3 stays exact down to a 20-bit window and E5M2 down
  to 24 bits; at 16 bits about 0.6% of results differ (`docs/fp8_mode.md`).
* RedMulE with the dual-path compute element (`docs/redmule_integration.md`): bit-exact in
  RedMulE's testbench for packed FP8 (32 of 32 tests), INT8 (19 of 19) and INT4 (16 of 16),
  with every signedness combination, sizes from 1 x 1 x 1 elements to 128 x 128 x 128, both
  hand examples, and the FP16 path still passes all 15 tests taken from RedMulE's own
  regression list; seven negative controls fail as they must. Same results with
  memory-stall probabilities 0.0 and 0.25 (RedMulE's CI settings). Integer partial sums
  reach 22 bits in these tests, so the 32-bit chain is exercised.
* A packed GEMM takes exactly as many cycles as the FP16 GEMM with the same number of 16-bit
  elements (24 x 16 x 16 elements: 160 cycles without stalls) and does two (FP8, INT8) or
  four (INT4) times the multiply-adds.
* RedMulE's own MATMUL stops on an assertion at most sizes, also in the unmodified RTL
  (`scripts/redmule_matmul_repro.sh`); GEMM is not affected.
* Estimate (second version, with the measured packed throughput): the faster GEMM alone
  speeds up ResNet-8 by 1.03x (FP8 / INT8) or 1.05x (INT4), because RedMulE's GEMM is only
  6.8% of the convolution time; with 8-bit data in memory 1.17x (only DMA shrinks) to 1.80x
  (DMA and Spatz work shrink) for FP8 / INT8, and 1.19x to 1.84x for INT4. The first
  version, with 8-bit operands at FP16 speed, gave 1.13x to 1.70x.
* GVSoC (`docs/gvsoc_packed_formats.md`): the extended RedMulE model's C++ port matches the
  Python models on 431,072 vectors; on a 2 x 2 MAGIA, 10 GEMMs in FP16, FP8, INT8 and INT4
  (2,979 outputs) match the golden data bit for bit, and wrong formats are caught. The same
  number of elements takes the same cycles in every format (351 cycles at 24 x 48 x 16).
* Same-layer latency (`docs/layer_latency.md`): each ResNet-8 convolution GEMM in four
  formats, all outputs bit-exact. With reductions of 144 values or more, FP8 / INT8 run
  1.87x to 1.99x and INT4 3.2x to 3.9x faster than FP16; over the nine convolutions RedMulE's
  time drops 1.89x / 3.30x (RTL, no stalls) and 1.88x / 3.16x (GVSoC). Short reductions gain
  less (RedMulE runs at least 16 elements): the 16-value layer gains nothing.
* FPGA (`docs/fpga_synthesis.md`, Vivado 2025.2.1, xc7z020clg400-1, post-route): one
  compute element takes 812 LUTs + 1 DSP at 52 MHz in FP16; adding INT8 / INT4 gives
  1,331 LUTs at 51 MHz; adding FP8 gives 4,957 LUTs at 13 MHz, because the FP8 path is one
  138-level combinational stage. INT modes are cheap; FP8 needs a pipelined, narrower path.

## What is from Jack and what is not

* From Jack: 8-bit products from four 4-bit sub-multipliers (Sec. III-A1); one shift per
  position class across four products in INT8 (Sec. III-A3); FP8 significands multiplied on
  the same sub-multipliers, aligned to the largest exponent and summed as integers with one
  normalization and rounding (Sec. III-A2).
* Not from Jack: an accumulation input for RedMulE's chain, INT32 accumulation in integer
  modes, FP16 accumulation with round-to-nearest-even in FP8 modes (Jack truncates), and a
  42-bit default window (Jack's width is not stated). In RedMulE, the 32-bit partial-sum
  chain, the sign extension of Y and the output stage are our own design. bf16, the MX
  formats and Jack's bypassable input links are not implemented.
* In INT8 mode both integer modes share the 16 multipliers and four column adders; the last
  additions are still written separately for INT8 and INT4.

## Next steps

1. Recompute the AI-assisted parts by hand (hand examples in `docs/fp8_mode.md`,
   `docs/redmule_integration.md` and the weekly report).
2. Confirm option B (32-bit partial sums inside the engine, conversion at the row outputs)
   with Steven; then step 2: INT8 outputs packed two per element, a real scale (fixed-point
   multiplier and shift, per tensor or per channel), zero point, ReLU, maybe a 32-bit bias.
3. Synthesize: the unit per mode and window width, and the compute element with both paths,
   against RedMulE's FP16 FMA; then a narrower unit sized for one 16-bit element.
4. Run ResNet-8 with packed formats on GVSoC (the model is ready): quantized and packed
   weights, W regrouped in im2col, the conversion between layers, an SDK helper for the new
   registers. Later, the patched RedMulE in the MAGIA RTL.
