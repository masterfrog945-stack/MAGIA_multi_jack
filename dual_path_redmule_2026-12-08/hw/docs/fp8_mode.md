# FP8 modes of the Jack-style unit

The unit (`rtl/jack_unit.sv`) now has four modes on the same 16 small multipliers:
INT8, INT4, FP8 E4M3 and FP8 E5M2. This note covers the two FP8 modes. The model,
RTL, tests and this note were written with an AI assistant; the hand example below is
there so the arithmetic can be recomputed independently.

## What one evaluation computes

```
acc_out = round_FP16( acc_in + x_0*w_0 + x_1*w_1 + ... + x_15*w_15 )
```

* x_k, w_k: 16 FP8 values each, byte k of the 128-bit operand words.
* acc_in, acc_out: FP16, the partial sum that a RedMulE row passes from one compute
  element to the next (low 16 bits of the 32-bit accumulator port).
* One rounding at the end, round to nearest, ties to even.

## The steps (Jack Unit Sec. III-A2)

1. **Decode.** Every FP8 value becomes a sign, a 4-bit significand with its hidden bit
   (`sig4`) and an exponent: value = sig4 x 2^(exp - 3). E5M2's 3-bit significand gets a
   trailing zero so it also fills 4 bits. The FP16 partial sum becomes an 11-bit
   significand and an exponent: value = sig11 x 2^(exp - 10).
2. **Multiply significands on the existing sub-multipliers.** Sub-multiplier k computes
   sig4(x_k) x sig4(w_k), an 8-bit product, exactly as in INT4 mode but unsigned. The sign
   of the product is the XOR of the two signs; its exponent is exp(x_k) + exp(w_k) - 6
   (the exponent of its lowest bit).
3. **Exponent extractor.** Find the addend whose top bit is highest. That top sets a
   window of FP_W bits (42 by default) below it.
4. **Alignment.** Shift every product, and the partial sum, so all of them sit on the
   window's grid. Bits that would fall below the window are dropped. With 42 bits nothing
   is ever dropped in E4M3 mode.
5. **Integer sum.** Add the 17 aligned values with their signs, no rounding in between.
6. **Normalize and round.** Find the leading one, round to an 11-bit significand (ties to
   even), handle FP16 subnormals and overflow (to infinity).

Special values: any NaN, infinity times zero, or +infinity plus -infinity gives the FP16
NaN 0x7E00; otherwise an infinity (E5M2 or FP16 input) gives an FP16 infinity. E4M3 has no
infinity; S.1111.111 is its NaN. An exact zero is +0 unless every addend is a zero with a
minus sign.

## Worked example to recompute by hand (E4M3)

1.5 x 2.0 + (-0.5) x 0.75 + 1.0 = 3.625; operands x = (0x3C, 0xB0), w = (0x40, 0x34), the
other 14 products zero, acc_in = 0x3C00.

| Value | Code | Sign | Exponent field | Mantissa | sig4 | exp | Check: sig4 x 2^(exp-3) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1.5 | 0x3C | 0 | 0111 (7) | 100 | 1100 = 12 | 7 - 7 = 0 | 12 / 8 = 1.5 |
| 2.0 | 0x40 | 0 | 1000 (8) | 000 | 1000 = 8 | 1 | 8 / 4 = 2 |
| -0.5 | 0xB0 | 1 | 0110 (6) | 000 | 1000 = 8 | -1 | 8 / 16 = 0.5 |
| 0.75 | 0x34 | 0 | 0110 (6) | 100 | 1100 = 12 | -1 | 12 / 16 = 0.75 |

| Addend | Sub-multiplier product | Sign | Exponent of lowest bit | Value | Top bit |
| --- | --- | --- | --- | --- | --- |
| x0 * w0 | 12 x 8 = 96 | + | 0 + 1 - 6 = -5 | 96 x 2^-5 = 3 | -5 + 8 = 3 |
| x1 * w1 | 8 x 12 = 96 | - | -1 - 1 - 6 = -8 | 96 x 2^-8 = 0.375 | 0 |
| acc_in | 1024 (FP16 1.0) | + | 0 - 10 = -10 | 1 | -10 + 11 = 1 |

The highest top is 3, so the window's lowest bit has weight 2^(3 - 42) = 2^-39. Aligned:
96 << 34, 96 << 31 and 1024 << 29. Sum: 2^31 x (96 x 8 - 96 + 1024 / 4) = 2^31 x 928, so the
value is 928 x 2^31 x 2^-39 = 928 / 256 = 3.625. In FP16, 3.625 = 1.8125 x 2^1: exponent
field 1 + 15 = 16, mantissa 0.8125 x 1024 = 832, giving 0x4000 + 0x340 = **0x4340**. No
rounding is needed because 3.625 is exact in FP16.

## How it is checked

| Check | Result |
| --- | --- |
| FP16 rounding of the exact reference against NumPy (200,000 random values plus every exact tie between neighbouring FP16 values) | 231,743 equal |
| Model, E4M3, 42-bit window, against the exact reference (every code pair in one slot with 8 partial sums, random slots, random and finite-only words) | 604,288 equal |
| Model, E5M2, against the exact reference at a 66-bit window (wide enough to be exact) | 604,288 equal |
| RTL against the model in Verilator, all four modes | 603,250 vectors, 0 mismatches |
| RTL with ties rounded up instead of to even | 3,885 mismatches |
| RTL with the product alignment off by one bit | 282,006 mismatches |

The exact reference (`model/fp_reference.py`) shares no code with the model: it decodes
values straight from the format definitions into fractions, adds them exactly and rounds
exactly.

## How wide must the alignment window be?

From `model/fp8_window_study.py` (20,000 samples per row; full table in
`docs/fp8_window_study.txt`). "Network-like": activations ~ N(0, 1), weights ~ N(0, 0.5),
partial sums ~ N(0, 4). "Random codes": every finite FP8 code equally likely.

| Format | Data | 42 bits | 24 bits | 20 bits | 16 bits | 12 bits |
| --- | --- | --- | --- | --- | --- | --- |
| E4M3 | network-like | exact | exact | exact | 0.68% differ | 42.6% differ |
| E4M3 | random codes | exact | 0.04% | 0.53% | 7.25% | 55.4% |
| E5M2 | network-like | exact | exact | 0.01% | 0.60% | 28.0% |
| E5M2 | random codes | exact | 0.01% | 0.10% | 1.12% | 6.47% |

* For network-like data the window can shrink from 42 to about 24 bits without changing a
  single result in these samples, which would roughly halve the aligned adder width.
* Below 20 bits, results start to differ, and near cancellations the error can reach
  hundreds of FP16 ulp (largest errors in `docs/fp8_window_study.txt`).
* This is the area-versus-accuracy choice Jack makes by truncating; the paper does not
  state its window width.

## Differences from the Jack Unit

* FP16 accumulation input and output, for RedMulE's partial-sum chain (Jack has no
  accumulation input).
* Round to nearest even instead of truncation.
* A 42-bit window by default, so E4M3 is exact; Jack's width is not stated.
* bf16 and the MX formats are not implemented. bf16 needs the 8-bit significand path
  (2 x 2 sub-multipliers per product), like INT8.
* As in INT8 mode, the operands of all modes share one 128-bit port per side: FP8 uses all
  128 bits, INT4 64, INT8 32. Jack's bypassable links are not reproduced.

## Open points

* Window width: keep 42 (exact for E4M3) or reduce to about 24 after synthesis numbers.
* Area: not synthesized yet; the FP8 path adds 17 shifters, a 48-bit adder tree, a
  leading-one detector and a rounder next to the integer adders.
* Integration in RedMulE: done in packed form (`redmule_integration.md`). Each compute
  element feeds the unit one 16-bit element per operand, i.e. two FP8 values in slots 0 and
  1; the other 14 slots are tied to zero. Feeding all 16 slots would need 128 bits per
  operand per compute element, eight times RedMulE's element width.
