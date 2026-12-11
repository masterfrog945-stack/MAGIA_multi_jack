# Packed FP8, INT8 and INT4 on RedMulE: the dual-path compute element

Status: runs in RedMulE's standalone Verilator testbench, bit-exact against the golden
model, for FP16 (unchanged), packed FP8 and packed INT8 / INT4. Not yet in MAGIA, not
synthesized. The RTL changes, the golden model, the scripts and this note were written with
an AI assistant; the worked examples below are there so the arithmetic can be recomputed by
hand.

## What changed

Each of RedMulE's 64 compute elements (8 rows x 8) now has two arithmetic paths:

* the FP16 FMA, unchanged: `z = x * w + y`, one product per cycle;
* the Jack-style unit (`rtl/jack_unit.sv`, wrapped as `redmule/rtl/redmule_jack_fma.sv`),
  on 16-bit elements that each hold several narrow values:

| Format | Values per element | Products per compute element per cycle | Partial sum |
| --- | --- | --- | --- |
| FP8 E4M3 / E5M2 | 2 | 2 | FP16, rounded once per element (to nearest, ties to even) |
| INT8 (signed or unsigned) | 2 | 2 | INT32, exact |
| INT4 (signed or unsigned) | 4 | 4 | INT32, exact |

The multipliers inside the unit are Jack's (Noh et al., ISLPED 2025): products built from
shared 4-bit multipliers, same-position partial products added before one shift, FP8
significands on the same multipliers with alignment. Everything around the unit (the 32-bit
partial-sum chain and the output stage below) is our own RedMulE-side design; Jack's unit
has no accumulation input.

### Registers

| Field | Bits | Meaning |
| --- | --- | --- |
| `mcnfig1.jack_fmt` | 29:27 | 0 JackOff (reset value: FP16 FMA, RedMulE as before); 1 JackFp8E4M3; 2 JackFp8E5M2; 3 JackInt8; 4 JackInt4; 5-7 reserved, behave as 0 |
| `mcnfig1.jack_x_signed` | 30 | Integer modes: X values are two's complement (1) or unsigned (0) |
| `mcnfig1.jack_w_signed` | 31 | Integer modes: W values are two's complement (1) or unsigned (0) |
| `mcnfig3.jack_shift` | 20:16 | Integer modes: output shift (see below) |
| `mcnfig3.w_cols_offset` | 15:0 | Unchanged in function; narrowed from 32 bits to the 16 bits the hardware uses |

A packed job keeps the input and output formats at Float16 (so no cast happens), and N is
programmed in 16-bit elements: the number of values along the reduction divided by 2 (FP8,
INT8) or 4 (INT4).

### Partial sums: 32 bits inside the engine, 16 bits outside

Integer products overflow 16-bit partial sums at once (two INT8 products can reach
2 x (-128) x (-128) = 32,768), and a ResNet-8 dot product (576 terms) needs about 25 bits.
Within one job RedMulE keeps the partial sums inside the engine: every row's output is fed
straight back to its input until the reduction ends, and the Z buffer only supplies Y at
the start of an output tile and collects Z at the end. So only the engine is widened:

* the compute elements' accumulation input and output, the registers between them and the
  row feedback carry 32 bits (FP16 and FP8 use the low 16 bits; the upper half stays 0);
* in integer modes Y enters as an INT16 bias, sign-extended to 32 bits;
* in integer modes every result leaves the engine through an output stage:

```
z = sat16( floor(acc / 2^jack_shift + 1/2) )      round half up, clamp to [-32768, 32767]
```

The streamer, the X / W / Z buffers and the schedulers are unchanged and still move 16-bit
elements. This is option B of the options discussed (A: INT32 all the way to memory; B:
32 bits inside the engine and conversion at the row outputs), step 1: the conversion is a
power-of-two scale and the outputs are INT16.

```
              x (16 bit)     w (16 bit)      partial sum from the previous CE (32 bit)
                  |              |              |
   +--------------+--------------+--------------+------------------------------+
   |              v              v              v                 redmule_ce   |
   |   +-------------------+   +---------------------------------------+       |
   |   | redmule_fma       |   | redmule_jack_fma                      |       |
   |   | FP16: x*w + y     |   | jack_unit: y + sum of 2 (FP8, INT8)   |       |
   |   | (unchanged, uses  |   | or 4 (INT4) products; INT32 or FP16   |       |
   |   |  the low 16 bits) |   | same pipeline and handshake as the FMA|       |
   |   +---------+---------+   +-------------------+-------------------+       |
   |   clock on if jack_en = 0     clock on if jack_en = 1                     |
   |             +--------------> output mux <--------+                        |
   +--------------------------------+-------------------------------------------+
                                    v  32 bit
                     next CE ... last CE -> row register -> fed back (32 bit)
                                    |
                 engine output: integer modes sat16(round(acc / 2^shift)), else low 16 bits
                                    v  16 bit
                                Z buffer (unchanged)
```

The min/max unit for RedMulE's GEMM-Ops is untouched; GEMM-Ops are not supported in packed
modes, only GEMM and MATMUL.

### Files

| File (in `redmule/`) | Change |
| --- | --- |
| `rtl/ctrl/redmule_regif.rdl` | New fields `jack_fmt`, `jack_x_signed`, `jack_w_signed` (mcnfig1), `jack_shift` (mcnfig3), enum `jack_fmt_e`; `w_cols_offset` narrowed to 16 bits |
| `rtl/ctrl/regif/redmule_regif.sv`, `redmule_regif_pkg.sv` | Regenerated from the RDL with PeakRDL-regblock 1.3.1 (`scripts/regen_redmule_regif.sh`; on the unmodified RDL it reproduces the committed files byte for byte) |
| `rtl/redmule_pkg.sv` | `jack_fmt_e`; the new fields in the job configuration and in the engine control |
| `rtl/ctrl/redmule_target_decoder.sv` | Register fields to job configuration |
| `rtl/redmule_tiler.sv` | Keeps the new fields (the tiler copies job fields one by one) |
| `rtl/redmule_inst_decoder.sv` | XIF instruction path: always JackOff |
| `rtl/redmule_scheduler.sv` | `jack_en` for codes 1-4; `jack_mode` = the unit's mode code (0 INT8, 1 INT4, 2 E4M3, 3 E5M2); signedness and shift passed on |
| `rtl/redmule_engine.sv` | 32-bit row feedback, sign extension of Y, the output stage; passes the control to the rows |
| `rtl/redmule_row.sv` | 32-bit chain and registers between compute elements |
| `rtl/redmule_ce.sv` | Second path: clock gate, `redmule_jack_fma`, output mux; 32-bit partial sum in and out |
| `rtl/redmule_jack_fma.sv` (new) | `jack_unit` plus the FMA's pipeline registers and handshake |
| `rtl/redmule_top.sv` | The new fields in the verbose configuration printout |
| `Bender.yml` | Adds `../rtl/jack_unit.sv` (one copy of the unit, ours) and `rtl/redmule_jack_fma.sv` |
| `sw/hal_redmule.h` | `redmule_cfg_jack()` with format, signedness and shift; `redmule_cfg()` calls it with JackOff |
| `sw/archi_redmule.h`, `sw/hwpe_ctrl_target.h` | Codes and bit positions of the new fields (header edited by hand, see below) |
| `sw/redmule.c` | Programs `JACK_FMT`, `JACK_X_SIGNED`, `JACK_W_SIGNED`, `JACK_SHIFT` from the test's `tensor_dim.h` (0 if absent) |

`hwpe_ctrl_target.h` was not regenerated because the committed header is older than the
RDL: regenerating it also rewrites registers we did not touch. Only the defines of the new
and narrowed fields were edited.

All RedMulE changes are in `redmule_patch/0001-dual-path-jack-unit.patch` (against commit
`7fa9fbe8`; `git apply` on a clean checkout reproduces our tree exactly). Our own files:
`model/redmule_packed_golden.py`, `scripts/run_redmule_test.sh`, `scripts/redmule_suite.sh`,
`scripts/redmule_matmul_repro.sh`, `scripts/regen_redmule_regif.sh`.

### Why the new paths cannot change FP16 results

* With `jack_fmt` = 0, `jack_en` is 0: the output mux selects the FMA exactly as before, the
  Jack path's clock is off, Y is zero-extended, the upper half of every partial sum stays 0
  and the engine passes the low 16 bits to the Z buffer.
* `redmule_jack_fma` has the same number of pipeline registers as `redmule_fma` and copies
  its stage logic (valid / ready, flush, `reg_enable` stalls), so both paths produce their
  results in the same cycles. Its registers sit after the unit (the FMA puts its one
  register in the middle); that matters for timing, not for function.
* Measured: the FP16 tests give the same results and the same cycle counts as before.

## Data layout (software side)

With L values per element (2 for FP8 and INT8, 4 for INT4) and b bits per value (8 or 4),
value l of an element sits in bits [b*l + b-1 : b*l]:

| Tensor | In memory | What RedMulE sees |
| --- | --- | --- |
| X (M x N) | row-major, unchanged | M x N/L elements; element j of row m holds X[m][L*j .. L*j+L-1] |
| W (N x K) | regrouped by software | N/L x K elements; element (j, k) holds W[L*j .. L*j+L-1][k] |
| Y, Z (M x K) | 16 bit, unchanged | FP16 (FP8 modes) or INT16 (integer modes) |

X needs no change because consecutive values of a row already form the groups. W does: in
a row-major W, W[L*j][k] and W[L*j+1][k] are K values apart, so software interleaves groups
of rows. In the ResNet-8 kernel, W is the im2col matrix, so this can be folded into the
im2col step that builds it.

## Order of the arithmetic

For every output Z[m][k] (this is the order of RedMulE's compute-element chain, the same
order RedMulE's own FP16 golden model uses):

```
FP8:      acc = Y[m][k]                                  (MATMUL: +0)
          for j = 0 .. N/2 - 1:
              acc = round_FP16(acc + X[m][2j] * W[2j][k] + X[m][2j+1] * W[2j+1][k])
          Z[m][k] = acc

integer:  acc = Y[m][k] (INT16, sign-extended)           (MATMUL: 0)
          for j = 0 .. N/L - 1:
              acc = acc + sum over l of X[m][L*j+l] * W[L*j+l][k]       (INT32, exact)
          Z[m][k] = sat16(floor(acc / 2^shift + 1/2))
```

The FP8 path rounds once per element (per two products); the FP16 path rounds after every
product; the integer paths do not round until the output stage.

## Worked example 1 (E4M3)

A 1 x 4 x 1 GEMM: X = [1.5, -0.5, 3, 1/64], W = [2, 0.75, 1.125, -0.875] (one column),
Y = 1.0.

| Value | Code | Sign | Exponent field | Mantissa | Check: (1 + mantissa/8) x 2^(field - 7) |
| --- | --- | --- | --- | --- | --- |
| x0 = 1.5 | 0x3C | 0 | 0111 (7) | 100 | 1.5 x 2^0 |
| x1 = -0.5 | 0xB0 | 1 | 0110 (6) | 000 | 1.0 x 2^-1 |
| x2 = 3 | 0x44 | 0 | 1000 (8) | 100 | 1.5 x 2^1 |
| x3 = 1/64 | 0x08 | 0 | 0001 (1) | 000 | 1.0 x 2^-6 |
| w0 = 2 | 0x40 | 0 | 1000 (8) | 000 | 1.0 x 2^1 |
| w1 = 0.75 | 0x34 | 0 | 0110 (6) | 100 | 1.5 x 2^-1 |
| w2 = 1.125 | 0x39 | 0 | 0111 (7) | 001 | 1.125 x 2^0 |
| w3 = -0.875 | 0xB6 | 1 | 0110 (6) | 110 | 1.75 x 2^-1 |

Packed elements: X = 0xB03C, 0x0844; W = 0x3440, 0xB639; Y = 0x3C00.

1. Element 0: 1 + 1.5 x 2 + (-0.5) x 0.75 = 1 + 3 - 0.375 = 3.625, exact in FP16:
   0x4340 (the same numbers as the worked example in `fp8_mode.md`).
2. Element 1: 3.625 + 3 x 1.125 + (1/64) x (-0.875) = 3.625 + 3.375 - 0.013671875
   = 6.986328125. Between 4 and 8, FP16 values are 2^-8 apart:
   6.986328125 = (1024 + 764.5) x 2^-8, exactly halfway between mantissas 764 and 765.
   Ties go to the even one, 764: 0x4400 + 0x2FC = **0x46FC** = 6.984375.

RedMulE's RTL returns 0x46FC: `DATA=hand scripts/run_redmule_test.sh 1 4 1 E4M3x2`.

## Worked example 2 (INT8, signed)

A 1 x 4 x 1 GEMM: X = [100, -50, 7, -128], W = [3, 2, -4, 5] (one column), Y = 10,
shift 2.

| Value | Two's complement | | Value | Two's complement |
| --- | --- | --- | --- | --- |
| x0 = 100 | 0x64 | | w0 = 3 | 0x03 |
| x1 = -50 | 0xCE | | w1 = 2 | 0x02 |
| x2 = 7 | 0x07 | | w2 = -4 | 0xFC |
| x3 = -128 | 0x80 | | w3 = 5 | 0x05 |

Packed elements (second value in the high byte): X = 0xCE64, 0x8007; W = 0x0203, 0x05FC;
Y = 0x000A.

1. Element 0: 10 + 100 x 3 + (-50) x 2 = 10 + 300 - 100 = 210.
2. Element 1: 210 + 7 x (-4) + (-128) x 5 = 210 - 28 - 640 = -458 (INT32, nothing rounded).
3. Output stage: -458 / 2^2 = -114.5; plus 1/2 gives -114.0, floor -114. In 16-bit two's
   complement: 65536 - 114 = 65422 = **0xFF8E**. (Round half up sends the tie towards plus
   infinity: +114.5 would become 115, -114.5 becomes -114.)

Inside the unit each INT8 product comes from four 4-bit products (Jack's sub-multipliers).
Write x = 16 xH + xL with xH signed (-8..7) and xL unsigned (0..15). For x1 x w1:
-50 = 16 x (-4) + 14 and 2 = 16 x 0 + 2, so

```
(-50) x 2 = 256 (xH wH) + 16 (xH wL + xL wH) + xL wL
          = 256 (-4 x 0) + 16 (-4 x 2 + 14 x 0) + 14 x 2 = 0 - 128 + 28 = -100
```

RedMulE's RTL returns 0xFF8E: `DATA=hand scripts/run_redmule_test.sh 1 4 1 INT8x2`.

## How it is checked

* **Golden data.** `model/redmule_packed_golden.py` computes Z with the bit-exact model of
  the unit (`jack_fp8` with the RTL's 42-bit window; `jack_unit_any` for the integer modes),
  in the chain order above. Every output is also recomputed independently:
  * FP8: the exact reference (`fp_reference.py`, fractions) and float64 sums rounded to FP16
    by NumPy. For E4M3 both must agree (float64 is exact here); for E5M2 a difference would
    be reported (none so far).
  * Integers: plain integer arithmetic, and the output rounding written with fractions.
    Both must agree.
* **Comparison.** RedMulE's test program compares every output with tolerance 0
  (`redmule16_compare_int`, `ERR = 0`), so a pass means bit-exact. Errors are counted per
  32-bit word (two outputs).
* **Data sets.** FP8: normal (activations ~ N(0, 1), weights ~ N(0, 0.5), bias ~ N(0, 4));
  wide (finite codes with 2^-10 <= |v| <= 8); codes (every finite code; overflow to infinity
  and NaN happen). Integers: normal (rounded Gaussians, most values small, bias ~ N(0, 2000))
  and codes (every value equally likely, any INT16 bias), all four signedness combinations,
  the smallest shift without clamping, and runs with shift 0 where outputs clamp.
* **The 32-bit chain is exercised.** In the full-range integer tests the partial sums need
  up to 22 bits with sign, so a chain narrower than 32 bits would fail them.
* **Negative controls.** The same data with the wrong `jack_fmt` (the FMA path, or another
  packed format) or the wrong X signedness must fail, and do: in each of the seven controls
  all 192 compared words of a 24 x 32 x 16 (or 24 x 64 x 16) result differ.
* **Stalls.** The testbench injects random memory stalls (probability 0.05 by default;
  RedMulE's CI uses 0.0 and 0.25). The suite was run with all three.

### Results (Verilator 5.046, 2026-11-30)

| Testbench model (memory stall probability) | FP16 FMA path | Packed FP8 | Packed INT8 | Packed INT4 | Negative controls |
| --- | --- | --- | --- | --- | --- |
| 0.05 (RedMulE's default) | 15 of 15 pass | 32 of 32 pass | 19 of 19 pass | 16 of 16 pass | 7 of 7 fail, as they must |
| 0.0 (RedMulE's CI) | 14 of 14 pass | 31 of 31 pass | 18 of 18 pass | 16 of 16 pass | 7 of 7 fail |
| 0.25 (RedMulE's CI) | 14 of 14 pass | 31 of 31 pass | 18 of 18 pass | 16 of 16 pass | 7 of 7 fail |

The shapes are those of RedMulE's own regression list, from 1 x 1 x 1 to 128 x 128 x 128,
including sizes that do not fill the array (13, 15, 17, 33, ...), and the same shapes in the
packed formats with N doubled (FP8, INT8) or quadrupled (INT4), plus both hand examples,
MATMUL at 24 x 32 x 16 and two integer runs with shift 0, where 217 and 2 outputs clamp.
The 0.0 and 0.25 runs leave out the 128-size cases. Per-test tables:
`redmule_suite_results.md`.

### MATMUL: a bug in RedMulE itself

In this RedMulE revision (`7fa9fbe8`), MATMUL (Z = X * W, no Y) stops on an assertion in the
memory scheduler ("Trying to pop data although the FIFO is empty", `i_y_config_fifo`) at
most sizes: of seven sizes tried, only 24 x 16 x 16 runs through. It happens on the FP16 path
with the unit switched off, and in the unmodified RTL at exactly the same sizes
(`scripts/redmule_matmul_repro.sh`), so it is not caused by our change. RedMulE's regression
list has no MATMUL test, and its own FP16 MATMUL golden flow does not build (no
`y_input.h`). GEMM is not affected; a MATMUL can run as a GEMM with Y = 0. Worth telling
Steven and Manuele, in case MAGIA's kernels use MATMUL.

## Throughput

Every format takes the same number of cycles for the same number of 16-bit elements, so
the multiply-adds per cycle grow with the values per element. Measured:

| Elements (M x N x K) | Cycles, stall 0.0 / 0.05 / 0.25 | FP16 multiply-adds | FP8 or INT8 multiply-adds | INT4 multiply-adds |
| --- | --- | --- | --- | --- |
| 24 x 16 x 16 | 160 / 237 / 1,866 | 6,144 | 12,288 | 24,576 |
| 48 x 48 x 48 | 1,822 / 2,604 / 21,882 | 110,592 | 221,184 | 442,368 |
| 128 x 128 x 128 | - / 42,830 / - | 2,097,152 | 4,194,304 | - |

Without stalls the counts are identical across formats. With random stalls they differ by
at most 2 cycles (the random stall pattern meets slightly different test programs).

So at 24 x 16 x 16 elements, including setup and drain: about 38 FP16, 77 FP8 or INT8, or 154
INT4 multiply-adds per cycle. Peak: 64 compute elements x 1, 2 or 4 = 64, 128 or 256 per
cycle. X and W also need half (FP8, INT8) or a quarter (INT4) of the bytes per
multiply-add. How much of this reaches a whole network is a separate question: in the
measured FP16 profile of ResNet-8, RedMulE's GEMM is only 6.8% of the convolution time.
The estimate built on that profile and on these measurements (`int8_estimate.md`) gives
1.03x (FP8 / INT8) and 1.05x (INT4) for the network from the faster GEMM alone, and
1.17x to 1.80x (FP8 / INT8) or 1.19x to 1.84x (INT4) once the data move as 8 bits.

## Cost of the integer path

* 2,048 extra flip-flops: per compute element 16 more bits in the row register after it and
  16 more in the unit's pipeline register (64 x 32). The row registers are clocked in every
  mode, so FP16 jobs pay for their upper halves too (their data stay 0, so they do not
  toggle).
* Eight output stages (a 33-bit adder, a 0-31 bit shifter and a clamp each) and the wider
  feedback multiplexers in the engine.
* Area and power are not measured; that needs synthesis.

## Limitations

* Each compute element instantiates the whole 16-slot unit; a 16-bit element uses at most 8
  of its 16 small multipliers (INT8: two products of four each). Synthesis should remove
  some unused logic, but a unit sized for one element is the area-efficient version.
* The pipeline register sits after the unit, so its critical path is a whole unit
  evaluation. Timing is unknown until synthesis.
* Integer outputs are INT16 (step 1). The next layer needs INT8, packed two per element.
* The output scale is a power of two; Y (the bias) is limited to INT16.
* Each reduction must finish inside one RedMulE job; if a kernel splits a reduction over
  several jobs, its INT32 partial sums would have to pass through memory (option A).
* No IEEE status flags from the Jack path; GEMM-Ops are not supported in packed modes.
* W must be regrouped by software (pairs or groups of four rows).
* The MAGIA RTL (its RedMulE dependency) and the SDK's `redmule.h` do not know the new
  fields yet. GVSoC's RedMulE model does (`gvsoc_packed_formats.md`).

## Next: step 2 of option B

* INT8 outputs packed two per element (the next layer reads them directly, and the output
  traffic halves).
* A real scale: multiply by a fixed-point factor before the shift (per tensor first, per
  output channel if needed), a zero point and an optional ReLU clamp.
* A 32-bit bias, if INT16 is too narrow for real networks.
