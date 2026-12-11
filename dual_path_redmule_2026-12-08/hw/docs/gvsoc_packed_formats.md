# Packed formats in GVSoC (MAGIA's RedMulE model)

Status: GVSoC's RedMulE model, `light_redmule_v2.cpp` (the one the `magia_v4` tile uses),
now runs packed FP8, INT8 and INT4 jobs with the same results as the patched RTL, bit for
bit. FP16 is unchanged. The model change, the checks and this note were written with an AI
assistant.

## What changed in the model

| Part | Change |
| --- | --- |
| Registers | `mcnfig1` bits 29:27 = `jack_fmt`, bits 30 and 31 = X and W signed. The output format is read from bits 26:25, as in the RTL; the model used to read bits 27:25, which overlapped `jack_fmt`. `mcnfig3` (offset 0x3C) bits 20:16 = `jack_shift`; the model still ignores `w_cols_offset` in bits 15:0 |
| Compute | With `jack_fmt` set, each N tile of a Z tile goes through `matmul_jack` instead of `matmul_fp16`. FP8: a C++ port of the bit-exact Python model (42-bit window, one rounding per element). Integers: exact INT32 arithmetic, then the output stage `sat16(floor(acc / 2^shift + 1/2))` |
| 32-bit sums | The model keeps a Z tile's partial sums in a 16-bit buffer between N tiles. Integer modes add an INT32 buffer per Z tile, started from the sign-extended Y; the RTL keeps these sums inside the engine |
| Timing | Unchanged. The model's timing depends only on element and tile counts, which matches the RTL measurement (same cycles per 16-bit element in every format) |
| Checks | A packed job needs Float16 input and output formats; otherwise the model stops with an error. Reserved `jack_fmt` codes (5 to 7) behave as 0, as in the RTL |

## How it is checked

1. **The port alone.** `gvsoc_port/check_port.sh` cuts the helper functions out of the model
   file, compiles them with a small harness and replays vectors from the Python models:
   431,072 vectors (every lane-0 FP8 pair in both formats, random elements, INT8 and INT4
   with every signedness, the output stage), 0 mismatches.
2. **Whole jobs in GVSoC.** The MAGIA SDK test `test_jack_gemm` (`gvsoc_port/run_sdk_test.sh`)
   runs 10 GEMMs on tile 0 of a 2 x 2 MAGIA: FP16 twice, FP8 E4M3, FP8 E5M2, INT8 twice
   (one with unsigned X and the odd size 17 x 34 x 17), INT4 twice (one where outputs clamp)
   and both hand examples. The golden data come from `model/redmule_packed_golden.py`, the
   same golden model the RTL is tested against. All 2,979 outputs match bit for bit. Several
   cases span three N tiles, so the INT32 sums kept between N tiles are exercised.
3. **Negative control.** The same data with the wrong format or signedness on three cases:
   384, 384 and 378 of 384 outputs differ; the other cases still pass.
4. **FP16 unchanged.** `gvsoc_port/resnet8_ab.sh` runs the ResNet-8 FP16 `allconv` baseline
   on this machine twice, with the original and with the extended model. Both give 774,200
   network cycles (the stored baseline) and 0 mismatches in the test's comparison with the
   ONNX Runtime outputs, and their per-node profiles are identical. The original-model run
   also reproduces the stored per-node profile byte for byte.

## Cycles (RedMulE trace, `Finished : ... cyc`)

| Elements (M x N x K) | GVSoC cycles | Formats run | RTL testbench, no stalls |
| --- | --- | --- | --- |
| 24 x 16 x 16 | 166 | FP16 | 160 |
| 24 x 48 x 16 | 351 | FP16, FP8 E4M3, FP8 E5M2, INT8, INT4 | not run |
| 17 x 17 x 17 | 377 | INT8 | not run |

The same number of 16-bit elements takes the same cycles in every format, so FP8 and INT8
do twice and INT4 four times the multiply-adds of FP16 per cycle. GVSoC's timing is an
approximation of the RTL: 166 against 160 cycles at 24 x 16 x 16.

## How a kernel uses a packed format

The SDK's `redmule_gemm()` (`drivers/redmule16`) always programs FP16. A kernel that wants a
packed format writes the registers itself, as `jack_gemm()` in
`tests/magia/mesh/jack_gemm/src/test.c` does (or calls an SDK helper with the extra
arguments, still to be added):

```c
mcfg0 = (k << 16) | m;
mcfg1 = n_elements | (1 << 20) /* GEMM */ | (1 << 23) /* FP16 in */ | (1 << 25) /* FP16 out */
      | (jack_fmt << 27) | (x_signed << 30) | (w_signed << 31);
mcfg3 = shift << 16;                       /* integer modes only */
/* then X, W, Z addresses, ARITH 0x480 and the commit trigger, as redmule16_gemm() */
```

| Data | Layout |
| --- | --- |
| X | Row-major, unchanged: consecutive 8-bit (or 4-bit) values of a row already form the 16-bit elements |
| W | Regrouped: element (j, k) holds W[L j .. L j + L - 1][k] (L = 2 for FP8 / INT8, 4 for INT4) |
| Y, Z | FP16 in FP8 modes; INT16 in integer modes (Y = bias, Z = sat16 of the shifted sum) |
| n | Counted in 16-bit elements: the reduction length divided by L |

What ResNet-8 still needs before it can run packed:

1. Weights quantized to FP8, INT8 or INT4 and packed (offline).
2. The im2col step on Spatz writing W in the regrouped order as 8-bit values; INT4 also
   needs nibble packing, since Spatz has no 4-bit element type.
3. Between layers, outputs converted to the next layer's format: FP16 to FP8, or INT16 to
   INT8 (until step 2 of the integer path packs INT8 outputs in RedMulE).
4. In integer modes the bias can come through Y, so Spatz's bias add can go.

## Files

| File | What it is |
| --- | --- |
| `gvsoc_patch/0001-light-redmule-v2-jack-packed-formats.patch` | The model change (GVSoC `pulp` submodule) |
| `gvsoc_patch/0002-sdk-test-jack-gemm.patch` | The SDK test (its `include/test.h` is generated) |
| `gvsoc_port/check_port.sh`, `gen_port_vectors.py`, `port_test.cpp` | Check 1 |
| `gvsoc_port/gen_sdk_test.py`, `run_sdk_test.sh` | Check 2 (`NO_GEN=1` keeps a hand-edited `test.h`, used for check 3) |
| `gvsoc_port/resnet8_ab.sh` | Check 4 |

The GVSoC copy the ResNet-8 runs share (`~/thesis/magia-sdk-resnet8/gvsoc`) is now built
with the extended model.
