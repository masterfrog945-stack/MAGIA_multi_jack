# HAQ search (DDPG) on ResNet-8

Reward on val (5,000 images), best val policy evaluated once on test (5,000 images). Cells: weight bits / activation bits (16 = FP16). conv_0 fixed at 8/8, fc FP16. Budget = exact BitOPs of the greedy pick named in the run.

| Run | Method | c0 | c1 | c2 | c3 | c4 | c5 | c6 | c7 | c8 | BitOPs | Cycles | Network speedup | Val top-1 (Δ) | Test top-1 (Δ, 95 % CI) |
|---|---|---|---|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|
| int4-8_at_greedy0.5 | haq | 8/8 | 8/8 | 8/8 | 8/8 | 8/4 | 8/4 | 8/8 | 8/8 | 8/4 | 0.1910 | 0.883 | 1.119x | 86.76 (-0.08) | 87.3 (-0.22, ±0.42) |
| int4-8_at_greedy0.5 | greedy | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 | 8/4 | 8/4 | 8/8 | 8/4 | 0.2015 | 0.878 | 1.125x | 86.66 (-0.18) | 87.36 (-0.16, ±0.4) |
| int4-8_at_greedy1.0 | haq | 8/8 | 8/4 | 8/4 | 4/4 | 8/4 | 8/4 | 4/4 | 8/4 | 8/4 | 0.1281 | 0.932 | 1.066x | 86.34 (-0.50) | 86.26 (-1.26, ±0.55) |
| int4-8_at_greedy1.0 | greedy | 8/8 | 8/4 | 8/4 | 4/4 | 8/4 | 8/4 | 4/4 | 8/4 | 8/4 | 0.1281 | 0.932 | 1.066x | 86.34 (-0.50) | 86.26 (-1.26, ±0.55) |
| int2-8_at_greedy1.0 | haq | 8/8 | 6/5 | 5/5 | 6/3 | 6/6 | 5/6 | 6/6 | 6/6 | 5/7 | 0.1261 | 0.860 | 1.145x | 86.52 (-0.32) | 86.6 (-0.92, ±0.53) |
| int2-8_at_greedy1.0 | greedy | 8/8 | 8/4 | 8/4 | 4/4 | 8/4 | 8/4 | 4/4 | 8/4 | 8/4 | 0.1281 | 0.932 | 1.066x | 86.34 (-0.50) | 86.26 (-1.26, ±0.55) |

| Run | Episodes | Warm-up | Unique policies evaluated | Best found at episode | Best val after warm-up only | Minutes |
|---|---:|---:|---:|---:|---:|---:|
| int4-8_at_greedy0.5 | 300 | 50 | 109 | 79 | 86.62 | 3.1 |
| int4-8_at_greedy1.0 | 300 | 50 | 100 | 119 | 84.86 | 2.5 |
| int2-8_at_greedy1.0 | 300 | 50 | 232 | 162 | 83.14 | 6.4 |
