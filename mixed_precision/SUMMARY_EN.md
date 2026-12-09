# ResNet-8 mixed-precision per-layer sensitivity

A host-side PyTorch simulation of how lowering the precision of each layer affects ResNet-8's accuracy on
CIFAR-10. It uses the SDK's FP16 ONNX model (the current allconv baseline, SHA-256 `d3429b37…`) and does not change
MAGIA, GVSoC, the RedMulE RTL or the deployment code.

## What the numbers mean

- **val:** 5,000 CIFAR-10 test images used for every decision. All-FP16 reaches 86.84% Top-1 on them
  (4,342 of 5,000 correct).
- **Each row:** only that layer is lowered; the other eight stay FP16.
- **Table values:** change in Top-1 against all-FP16, in percentage points (pp); negative means accuracy lost. One
  image is 0.02 pp, and changes within about ±0.1–0.3 pp mostly fall inside the 95% paired confidence interval,
  so they are noise (per-cell intervals: [layer_sensitivity.csv](results/layer_sensitivity.csv)).
- **MAC share:** the layer's share of the network's 12.5 M multiply-accumulates per image.
- **Formats:** FP8 E4M3 has 1 sign, 4 exponent and 3 mantissa bits (IEEE-style, maximum 240); INT8 is W8A8 and
  INT4 is W4A4 (weight bits / activation bits).

| Layer | ONNX node | Type | MAC share | FP8 E4M3 | INT8 (W8A8) | INT4 (W4A4) |
|---|---:|---|---:|---:|---:|---:|
| conv_0 | 0 | 3×3/1, image input | 3.5 % | **−5.18** | +0.02 | **−20.08** |
| conv_1 | 3 | 3×3/1 | 18.9 % | −0.36 | −0.10 | **−3.50** |
| conv_2 | 6 | 3×3/1 | 18.9 % | −0.12 | −0.08 | −0.94 |
| conv_3 | 10 | 1×1/2 shortcut | 1.0 % | −0.10 | +0.04 | −0.04 |
| conv_4 | 11 | 3×3/2 | 9.4 % | −0.52 | 0.00 | **−2.44** |
| conv_5 | 14 | 3×3/1 | 18.9 % | +0.08 | 0.00 | −0.56 |
| conv_6 | 18 | 1×1/2 shortcut | 1.0 % | −0.02 | +0.06 | +0.28 |
| conv_7 | 19 | 3×3/2 | 9.4 % | 0.00 | −0.06 | −0.66 |
| conv_8 | 22 | 3×3/1 | 18.9 % | −0.26 | −0.08 | −0.92 |

Type is kernel size / stride; a shortcut is the 1×1 convolution on a residual branch.

![Layer sensitivity](results/layer_sensitivity_annotated.png)

The figure shows the table's numbers with the same sign: bars to the left mean accuracy lost. The callouts in the
figure explain what one bar means, what the black lines (95% confidence intervals) mean, and why a few bars point
right. The conv_0 INT4 bar (−20.08 pp) is cut at −6 pp.

## Findings

1. **INT8 is safe for every layer.** Each layer alone changes by at most ±0.10 pp, and all nine convolutions at INT8
   reach 86.72% (−0.12 pp, ±0.27).
2. **conv_0 is the most sensitive.** Its input is raw 0–255 pixels and each output channel has only 27 weights, so it
   loses 20 pp at INT4 and 5 pp at FP8; INT8 with scale 1 represents 8-bit pixels exactly, so conv_0 should stay
   INT8 or FP16.
3. **INT4 losses come from the weights, not the activations.** With only weights at INT4 (W4/A16), conv_0, conv_1
   and conv_4 lose 17.7, 3.1 and 2.5 pp; with only activations at INT4 (W16/A4), every layer except conv_0 (5.8 pp)
   loses less than 0.5 pp, so a search should choose weight and activation widths separately.
4. **At 8 bits, INT8 beats FP8 E4M3 on every sensitive layer.** E4M3 has only 3 mantissa bits (a relative step of
   up to 12.5%), and this small network with BatchNorm has activations of at most 7–16 outside conv_0, so FP8's
   extra range is not needed.
5. **The 1×1 shortcut convolutions (conv_3, conv_6) are barely sensitive.** Each is only 1% of the MACs, so lowering
   them saves little.
6. **GVSoC's FP8 cannot be used for deployment experiments yet.** The SDK always configures FP16, and GVSoC's FP8
   GEMM accumulates in FP8 with a carry bug in its conversion, so one 3×3 layer computed this way loses 30–70 pp;
   with FP16 accumulation, as in the official RedMulE design, the results equal the FP8 column above.
7. **Combined layers do not simply add up.** conv_0 at INT8 with the other eight layers at FP8 loses only 0.76 pp,
   but with the other eight at INT4 it loses 11.40 pp, more than the 8.8 pp sum of the single-layer losses.
