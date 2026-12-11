# RedMulE regression results (2026-11-30)

Produced by `scripts/redmule_suite.sh` (Verilator 5.046) on three testbench models that differ only in the probability of random memory stalls. Every PASS is a bit-exact match of all outputs; the rows marked "forced" are negative controls that must FAIL. For the integer formats the Data column gives the signedness of X and W (s = two's complement, u = unsigned), the width the partial sums need, the output shift and how many outputs clamp to INT16. The 0.0 and 0.25 runs use the quick set (no 128-size cases).

## Stall probability 0.05

| Path | Format | Op | M | N | K | Data | MACs | Cycles | Expected | Result |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FMA | FP16 | gemm | 1 | 1 | 1 | - | 1 | 83 | PASS | PASS |
| FMA | FP16 | gemm | 1 | 16 | 1 | - | 16 | 83 | PASS | PASS |
| FMA | FP16 | gemm | 2 | 24 | 8 | - | 384 | 113 | PASS | PASS |
| FMA | FP16 | gemm | 4 | 32 | 4 | - | 512 | 140 | PASS | PASS |
| FMA | FP16 | gemm | 12 | 16 | 16 | - | 3072 | 157 | PASS | PASS |
| FMA | FP16 | gemm | 12 | 30 | 15 | - | 5400 | 241 | PASS | PASS |
| FMA | FP16 | gemm | 16 | 16 | 13 | - | 3328 | 167 | PASS | PASS |
| FMA | FP16 | gemm | 16 | 32 | 33 | - | 16896 | 654 | PASS | PASS |
| FMA | FP16 | gemm | 17 | 17 | 17 | - | 4913 | 534 | PASS | PASS |
| FMA | FP16 | gemm | 24 | 16 | 16 | - | 6144 | 237 | PASS | PASS |
| FMA | FP16 | gemm | 24 | 20 | 32 | - | 15360 | 581 | PASS | PASS |
| FMA | FP16 | gemm | 32 | 48 | 25 | - | 38400 | 1173 | PASS | PASS |
| FMA | FP16 | gemm | 33 | 33 | 33 | - | 35937 | 1862 | PASS | PASS |
| FMA | FP16 | gemm | 48 | 48 | 48 | - | 110592 | 2604 | PASS | PASS |
| FMA | FP16 | gemm | 128 | 128 | 128 | - | 2097152 | 42830 | PASS | PASS |
| Jack | E4M3x2 | gemm | 1 | 2 | 1 | normal | 2 | 83 | PASS | PASS |
| Jack | E5M2x2 | gemm | 1 | 2 | 1 | wide | 2 | 83 | PASS | PASS |
| Jack | E5M2x2 | gemm | 1 | 32 | 1 | wide | 32 | 83 | PASS | PASS |
| Jack | E4M3x2 | gemm | 1 | 32 | 1 | codes | 32 | 83 | PASS | PASS |
| Jack | E4M3x2 | gemm | 2 | 48 | 8 | codes | 768 | 113 | PASS | PASS |
| Jack | E5M2x2 | gemm | 2 | 48 | 8 | normal | 768 | 113 | PASS | PASS |
| Jack | E5M2x2 | gemm | 4 | 64 | 4 | normal | 1024 | 140 | PASS | PASS |
| Jack | E4M3x2 | gemm | 4 | 64 | 4 | wide | 1024 | 140 | PASS | PASS |
| Jack | E4M3x2 | gemm | 12 | 32 | 16 | wide | 6144 | 157 | PASS | PASS |
| Jack | E5M2x2 | gemm | 12 | 32 | 16 | codes | 6144 | 157 | PASS | PASS |
| Jack | E5M2x2 | gemm | 12 | 60 | 15 | codes | 10800 | 241 | PASS | PASS |
| Jack | E4M3x2 | gemm | 12 | 60 | 15 | normal | 10800 | 241 | PASS | PASS |
| Jack | E4M3x2 | gemm | 16 | 32 | 13 | normal | 6656 | 167 | PASS | PASS |
| Jack | E5M2x2 | gemm | 16 | 32 | 13 | wide | 6656 | 167 | PASS | PASS |
| Jack | E5M2x2 | gemm | 16 | 64 | 33 | wide | 33792 | 654 | PASS | PASS |
| Jack | E4M3x2 | gemm | 16 | 64 | 33 | codes | 33792 | 654 | PASS | PASS |
| Jack | E4M3x2 | gemm | 17 | 34 | 17 | codes | 9826 | 534 | PASS | PASS |
| Jack | E5M2x2 | gemm | 17 | 34 | 17 | normal | 9826 | 534 | PASS | PASS |
| Jack | E5M2x2 | gemm | 24 | 32 | 16 | normal | 12288 | 237 | PASS | PASS |
| Jack | E4M3x2 | gemm | 24 | 32 | 16 | wide | 12288 | 237 | PASS | PASS |
| Jack | E4M3x2 | gemm | 24 | 40 | 32 | wide | 30720 | 581 | PASS | PASS |
| Jack | E5M2x2 | gemm | 24 | 40 | 32 | codes | 30720 | 581 | PASS | PASS |
| Jack | E5M2x2 | gemm | 32 | 96 | 25 | codes | 76800 | 1173 | PASS | PASS |
| Jack | E4M3x2 | gemm | 32 | 96 | 25 | normal | 76800 | 1173 | PASS | PASS |
| Jack | E4M3x2 | gemm | 33 | 66 | 33 | normal | 71874 | 1862 | PASS | PASS |
| Jack | E5M2x2 | gemm | 33 | 66 | 33 | wide | 71874 | 1862 | PASS | PASS |
| Jack | E5M2x2 | gemm | 48 | 96 | 48 | wide | 221184 | 2604 | PASS | PASS |
| Jack | E4M3x2 | gemm | 48 | 96 | 48 | codes | 221184 | 2604 | PASS | PASS |
| Jack | E4M3x2 | matmul | 24 | 32 | 16 | normal | 12288 | 178 | PASS | PASS |
| Jack | E5M2x2 | matmul | 24 | 32 | 16 | wide | 12288 | 178 | PASS | PASS |
| Jack | E4M3x2 | gemm | 1 | 4 | 1 | hand | 4 | 83 | PASS | PASS |
| Jack | E4M3x2 | gemm | 128 | 256 | 128 | normal | 4194304 | 42830 | PASS | PASS |
| Jack | INT8x2 | gemm | 1 | 2 | 1 | normal; X s, W s; sums 13 bits; shift 0; 0 clamped | 2 | 83 | PASS | PASS |
| Jack | INT4x4 | gemm | 1 | 4 | 1 | codes; X u, W s; sums 16 bits; shift 0; 0 clamped | 4 | 83 | PASS | PASS |
| Jack | INT8x2 | gemm | 1 | 32 | 1 | codes; X u, W s; sums 18 bits; shift 2; 0 clamped | 32 | 83 | PASS | PASS |
| Jack | INT4x4 | gemm | 1 | 64 | 1 | normal; X s, W u; sums 13 bits; shift 0; 0 clamped | 64 | 83 | PASS | PASS |
| Jack | INT8x2 | gemm | 2 | 48 | 8 | normal; X s, W u; sums 16 bits; shift 0; 0 clamped | 768 | 113 | PASS | PASS |
| Jack | INT4x4 | gemm | 2 | 96 | 8 | codes; X u, W u; sums 17 bits; shift 1; 0 clamped | 1536 | 116 | PASS | PASS |
| Jack | INT8x2 | gemm | 4 | 64 | 4 | codes; X u, W u; sums 22 bits; shift 6; 0 clamped | 1024 | 140 | PASS | PASS |
| Jack | INT4x4 | gemm | 4 | 128 | 4 | normal; X s, W s; sums 13 bits; shift 0; 0 clamped | 2048 | 140 | PASS | PASS |
| Jack | INT8x2 | gemm | 12 | 32 | 16 | normal; X s, W s; sums 16 bits; shift 0; 0 clamped | 6144 | 157 | PASS | PASS |
| Jack | INT4x4 | gemm | 12 | 64 | 16 | codes; X u, W s; sums 16 bits; shift 0; 0 clamped | 12288 | 157 | PASS | PASS |
| Jack | INT8x2 | gemm | 12 | 60 | 15 | codes; X u, W s; sums 19 bits; shift 3; 0 clamped | 10800 | 240 | PASS | PASS |
| Jack | INT4x4 | gemm | 12 | 120 | 15 | normal; X s, W u; sums 14 bits; shift 0; 0 clamped | 21600 | 241 | PASS | PASS |
| Jack | INT8x2 | gemm | 16 | 32 | 13 | normal; X s, W u; sums 16 bits; shift 0; 0 clamped | 6656 | 167 | PASS | PASS |
| Jack | INT4x4 | gemm | 16 | 64 | 13 | codes; X u, W u; sums 17 bits; shift 1; 0 clamped | 13312 | 167 | PASS | PASS |
| Jack | INT8x2 | gemm | 16 | 64 | 33 | codes; X u, W u; sums 22 bits; shift 6; 0 clamped | 33792 | 654 | PASS | PASS |
| Jack | INT4x4 | gemm | 16 | 128 | 33 | normal; X s, W s; sums 14 bits; shift 0; 0 clamped | 67584 | 654 | PASS | PASS |
| Jack | INT8x2 | gemm | 17 | 34 | 17 | normal; X s, W s; sums 16 bits; shift 0; 0 clamped | 9826 | 534 | PASS | PASS |
| Jack | INT4x4 | gemm | 17 | 68 | 17 | codes; X u, W s; sums 17 bits; shift 1; 0 clamped | 19652 | 534 | PASS | PASS |
| Jack | INT8x2 | gemm | 24 | 32 | 16 | codes; X u, W s; sums 19 bits; shift 3; 0 clamped | 12288 | 237 | PASS | PASS |
| Jack | INT4x4 | gemm | 24 | 64 | 16 | normal; X s, W u; sums 14 bits; shift 0; 0 clamped | 24576 | 237 | PASS | PASS |
| Jack | INT8x2 | gemm | 24 | 40 | 32 | normal; X s, W u; sums 17 bits; shift 1; 0 clamped | 30720 | 581 | PASS | PASS |
| Jack | INT4x4 | gemm | 24 | 80 | 32 | codes; X u, W u; sums 17 bits; shift 1; 0 clamped | 61440 | 581 | PASS | PASS |
| Jack | INT8x2 | gemm | 32 | 96 | 25 | codes; X u, W u; sums 22 bits; shift 6; 0 clamped | 76800 | 1175 | PASS | PASS |
| Jack | INT4x4 | gemm | 32 | 192 | 25 | normal; X s, W s; sums 14 bits; shift 0; 0 clamped | 153600 | 1173 | PASS | PASS |
| Jack | INT8x2 | gemm | 33 | 66 | 33 | normal; X s, W s; sums 17 bits; shift 1; 0 clamped | 71874 | 1861 | PASS | PASS |
| Jack | INT4x4 | gemm | 33 | 132 | 33 | codes; X u, W s; sums 17 bits; shift 1; 0 clamped | 143748 | 1861 | PASS | PASS |
| Jack | INT8x2 | gemm | 48 | 96 | 48 | codes; X u, W s; sums 20 bits; shift 4; 0 clamped | 221184 | 2605 | PASS | PASS |
| Jack | INT4x4 | gemm | 48 | 192 | 48 | normal; X s, W u; sums 14 bits; shift 0; 0 clamped | 442368 | 2604 | PASS | PASS |
| Jack | INT8x2 | gemm | 24 | 96 | 16 | codes; X s, W s; sums 19 bits; shift 0; 217 clamped | 36864 | 486 | PASS | PASS |
| Jack | INT4x4 | gemm | 24 | 192 | 16 | codes; X u, W s; sums 17 bits; shift 0; 2 clamped | 73728 | 486 | PASS | PASS |
| Jack | INT8x2 | gemm | 24 | 64 | 32 | codes; X u, W s; sums 19 bits; shift 9; 0 clamped | 49152 | 674 | PASS | PASS |
| Jack | INT8x2 | matmul | 24 | 32 | 16 | codes; X s, W s; sums 18 bits; shift 2; 0 clamped | 12288 | 179 | PASS | PASS |
| Jack | INT4x4 | matmul | 24 | 64 | 16 | normal; X u, W s; sums 9 bits; shift 0; 0 clamped | 24576 | 178 | PASS | PASS |
| Jack | INT8x2 | gemm | 1 | 4 | 1 | hand; X s, W s; sums 10 bits; shift 2; 0 clamped | 4 | 83 | PASS | PASS |
| Jack | INT8x2 | gemm | 128 | 256 | 128 | codes; X s, W s; sums 20 bits; shift 4; 0 clamped | 4194304 | 42828 | PASS | PASS |
| Jack, jack_fmt forced to 0 | E4M3x2 | gemm | 24 | 32 | 16 | normal | 12288 | 237 | FAIL | FAIL |
| Jack, jack_fmt forced to 2 | E4M3x2 | gemm | 24 | 32 | 16 | normal | 12288 | 237 | FAIL | FAIL |
| Jack, jack_fmt forced to 1 | E5M2x2 | gemm | 24 | 32 | 16 | normal | 12288 | 237 | FAIL | FAIL |
| Jack, jack_fmt forced to 0 | INT8x2 | gemm | 24 | 32 | 16 | codes; X s, W s; sums 19 bits; shift 3; 0 clamped | 12288 | 237 | FAIL | FAIL |
| Jack, jack_fmt forced to 4 | INT8x2 | gemm | 24 | 32 | 16 | codes; X s, W s; sums 19 bits; shift 3; 0 clamped | 12288 | 237 | FAIL | FAIL |
| Jack, jack_fmt forced to 3 | INT4x4 | gemm | 24 | 64 | 16 | codes; X s, W s; sums 17 bits; shift 1; 0 clamped | 24576 | 237 | FAIL | FAIL |
| Jack, X signedness forced to 0 | INT8x2 | gemm | 24 | 32 | 16 | codes; X s, W s; sums 19 bits; shift 3; 0 clamped | 12288 | 237 | FAIL | FAIL |

unexpected results: 0

## Stall probability 0.0

| Path | Format | Op | M | N | K | Data | MACs | Cycles | Expected | Result |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FMA | FP16 | gemm | 1 | 1 | 1 | - | 1 | 72 | PASS | PASS |
| FMA | FP16 | gemm | 1 | 16 | 1 | - | 16 | 72 | PASS | PASS |
| FMA | FP16 | gemm | 2 | 24 | 8 | - | 384 | 98 | PASS | PASS |
| FMA | FP16 | gemm | 4 | 32 | 4 | - | 512 | 114 | PASS | PASS |
| FMA | FP16 | gemm | 12 | 16 | 16 | - | 3072 | 128 | PASS | PASS |
| FMA | FP16 | gemm | 12 | 30 | 15 | - | 5400 | 191 | PASS | PASS |
| FMA | FP16 | gemm | 16 | 16 | 13 | - | 3328 | 125 | PASS | PASS |
| FMA | FP16 | gemm | 16 | 32 | 33 | - | 16896 | 441 | PASS | PASS |
| FMA | FP16 | gemm | 17 | 17 | 17 | - | 4913 | 354 | PASS | PASS |
| FMA | FP16 | gemm | 24 | 16 | 16 | - | 6144 | 160 | PASS | PASS |
| FMA | FP16 | gemm | 24 | 20 | 32 | - | 15360 | 388 | PASS | PASS |
| FMA | FP16 | gemm | 32 | 48 | 25 | - | 38400 | 831 | PASS | PASS |
| FMA | FP16 | gemm | 33 | 33 | 33 | - | 35937 | 1296 | PASS | PASS |
| FMA | FP16 | gemm | 48 | 48 | 48 | - | 110592 | 1822 | PASS | PASS |
| Jack | E4M3x2 | gemm | 1 | 2 | 1 | normal | 2 | 72 | PASS | PASS |
| Jack | E5M2x2 | gemm | 1 | 2 | 1 | wide | 2 | 72 | PASS | PASS |
| Jack | E5M2x2 | gemm | 1 | 32 | 1 | wide | 32 | 72 | PASS | PASS |
| Jack | E4M3x2 | gemm | 1 | 32 | 1 | codes | 32 | 72 | PASS | PASS |
| Jack | E4M3x2 | gemm | 2 | 48 | 8 | codes | 768 | 98 | PASS | PASS |
| Jack | E5M2x2 | gemm | 2 | 48 | 8 | normal | 768 | 98 | PASS | PASS |
| Jack | E5M2x2 | gemm | 4 | 64 | 4 | normal | 1024 | 114 | PASS | PASS |
| Jack | E4M3x2 | gemm | 4 | 64 | 4 | wide | 1024 | 114 | PASS | PASS |
| Jack | E4M3x2 | gemm | 12 | 32 | 16 | wide | 6144 | 128 | PASS | PASS |
| Jack | E5M2x2 | gemm | 12 | 32 | 16 | codes | 6144 | 128 | PASS | PASS |
| Jack | E5M2x2 | gemm | 12 | 60 | 15 | codes | 10800 | 191 | PASS | PASS |
| Jack | E4M3x2 | gemm | 12 | 60 | 15 | normal | 10800 | 191 | PASS | PASS |
| Jack | E4M3x2 | gemm | 16 | 32 | 13 | normal | 6656 | 125 | PASS | PASS |
| Jack | E5M2x2 | gemm | 16 | 32 | 13 | wide | 6656 | 125 | PASS | PASS |
| Jack | E5M2x2 | gemm | 16 | 64 | 33 | wide | 33792 | 441 | PASS | PASS |
| Jack | E4M3x2 | gemm | 16 | 64 | 33 | codes | 33792 | 441 | PASS | PASS |
| Jack | E4M3x2 | gemm | 17 | 34 | 17 | codes | 9826 | 354 | PASS | PASS |
| Jack | E5M2x2 | gemm | 17 | 34 | 17 | normal | 9826 | 354 | PASS | PASS |
| Jack | E5M2x2 | gemm | 24 | 32 | 16 | normal | 12288 | 160 | PASS | PASS |
| Jack | E4M3x2 | gemm | 24 | 32 | 16 | wide | 12288 | 160 | PASS | PASS |
| Jack | E4M3x2 | gemm | 24 | 40 | 32 | wide | 30720 | 388 | PASS | PASS |
| Jack | E5M2x2 | gemm | 24 | 40 | 32 | codes | 30720 | 388 | PASS | PASS |
| Jack | E5M2x2 | gemm | 32 | 96 | 25 | codes | 76800 | 831 | PASS | PASS |
| Jack | E4M3x2 | gemm | 32 | 96 | 25 | normal | 76800 | 831 | PASS | PASS |
| Jack | E4M3x2 | gemm | 33 | 66 | 33 | normal | 71874 | 1296 | PASS | PASS |
| Jack | E5M2x2 | gemm | 33 | 66 | 33 | wide | 71874 | 1296 | PASS | PASS |
| Jack | E5M2x2 | gemm | 48 | 96 | 48 | wide | 221184 | 1822 | PASS | PASS |
| Jack | E4M3x2 | gemm | 48 | 96 | 48 | codes | 221184 | 1822 | PASS | PASS |
| Jack | E4M3x2 | matmul | 24 | 32 | 16 | normal | 12288 | 146 | PASS | PASS |
| Jack | E5M2x2 | matmul | 24 | 32 | 16 | wide | 12288 | 146 | PASS | PASS |
| Jack | E4M3x2 | gemm | 1 | 4 | 1 | hand | 4 | 72 | PASS | PASS |
| Jack | INT8x2 | gemm | 1 | 2 | 1 | normal; X s, W s; sums 13 bits; shift 0; 0 clamped | 2 | 72 | PASS | PASS |
| Jack | INT4x4 | gemm | 1 | 4 | 1 | codes; X u, W s; sums 16 bits; shift 0; 0 clamped | 4 | 72 | PASS | PASS |
| Jack | INT8x2 | gemm | 1 | 32 | 1 | codes; X u, W s; sums 18 bits; shift 2; 0 clamped | 32 | 72 | PASS | PASS |
| Jack | INT4x4 | gemm | 1 | 64 | 1 | normal; X s, W u; sums 13 bits; shift 0; 0 clamped | 64 | 72 | PASS | PASS |
| Jack | INT8x2 | gemm | 2 | 48 | 8 | normal; X s, W u; sums 16 bits; shift 0; 0 clamped | 768 | 98 | PASS | PASS |
| Jack | INT4x4 | gemm | 2 | 96 | 8 | codes; X u, W u; sums 17 bits; shift 1; 0 clamped | 1536 | 98 | PASS | PASS |
| Jack | INT8x2 | gemm | 4 | 64 | 4 | codes; X u, W u; sums 22 bits; shift 6; 0 clamped | 1024 | 114 | PASS | PASS |
| Jack | INT4x4 | gemm | 4 | 128 | 4 | normal; X s, W s; sums 13 bits; shift 0; 0 clamped | 2048 | 114 | PASS | PASS |
| Jack | INT8x2 | gemm | 12 | 32 | 16 | normal; X s, W s; sums 16 bits; shift 0; 0 clamped | 6144 | 128 | PASS | PASS |
| Jack | INT4x4 | gemm | 12 | 64 | 16 | codes; X u, W s; sums 16 bits; shift 0; 0 clamped | 12288 | 128 | PASS | PASS |
| Jack | INT8x2 | gemm | 12 | 60 | 15 | codes; X u, W s; sums 19 bits; shift 3; 0 clamped | 10800 | 191 | PASS | PASS |
| Jack | INT4x4 | gemm | 12 | 120 | 15 | normal; X s, W u; sums 14 bits; shift 0; 0 clamped | 21600 | 191 | PASS | PASS |
| Jack | INT8x2 | gemm | 16 | 32 | 13 | normal; X s, W u; sums 16 bits; shift 0; 0 clamped | 6656 | 125 | PASS | PASS |
| Jack | INT4x4 | gemm | 16 | 64 | 13 | codes; X u, W u; sums 17 bits; shift 1; 0 clamped | 13312 | 125 | PASS | PASS |
| Jack | INT8x2 | gemm | 16 | 64 | 33 | codes; X u, W u; sums 22 bits; shift 6; 0 clamped | 33792 | 441 | PASS | PASS |
| Jack | INT4x4 | gemm | 16 | 128 | 33 | normal; X s, W s; sums 14 bits; shift 0; 0 clamped | 67584 | 441 | PASS | PASS |
| Jack | INT8x2 | gemm | 17 | 34 | 17 | normal; X s, W s; sums 16 bits; shift 0; 0 clamped | 9826 | 354 | PASS | PASS |
| Jack | INT4x4 | gemm | 17 | 68 | 17 | codes; X u, W s; sums 17 bits; shift 1; 0 clamped | 19652 | 354 | PASS | PASS |
| Jack | INT8x2 | gemm | 24 | 32 | 16 | codes; X u, W s; sums 19 bits; shift 3; 0 clamped | 12288 | 160 | PASS | PASS |
| Jack | INT4x4 | gemm | 24 | 64 | 16 | normal; X s, W u; sums 14 bits; shift 0; 0 clamped | 24576 | 160 | PASS | PASS |
| Jack | INT8x2 | gemm | 24 | 40 | 32 | normal; X s, W u; sums 17 bits; shift 1; 0 clamped | 30720 | 388 | PASS | PASS |
| Jack | INT4x4 | gemm | 24 | 80 | 32 | codes; X u, W u; sums 17 bits; shift 1; 0 clamped | 61440 | 388 | PASS | PASS |
| Jack | INT8x2 | gemm | 32 | 96 | 25 | codes; X u, W u; sums 22 bits; shift 6; 0 clamped | 76800 | 831 | PASS | PASS |
| Jack | INT4x4 | gemm | 32 | 192 | 25 | normal; X s, W s; sums 14 bits; shift 0; 0 clamped | 153600 | 831 | PASS | PASS |
| Jack | INT8x2 | gemm | 33 | 66 | 33 | normal; X s, W s; sums 17 bits; shift 1; 0 clamped | 71874 | 1296 | PASS | PASS |
| Jack | INT4x4 | gemm | 33 | 132 | 33 | codes; X u, W s; sums 17 bits; shift 1; 0 clamped | 143748 | 1296 | PASS | PASS |
| Jack | INT8x2 | gemm | 48 | 96 | 48 | codes; X u, W s; sums 20 bits; shift 4; 0 clamped | 221184 | 1822 | PASS | PASS |
| Jack | INT4x4 | gemm | 48 | 192 | 48 | normal; X s, W u; sums 14 bits; shift 0; 0 clamped | 442368 | 1822 | PASS | PASS |
| Jack | INT8x2 | gemm | 24 | 96 | 16 | codes; X s, W s; sums 19 bits; shift 0; 217 clamped | 36864 | 352 | PASS | PASS |
| Jack | INT4x4 | gemm | 24 | 192 | 16 | codes; X u, W s; sums 17 bits; shift 0; 2 clamped | 73728 | 352 | PASS | PASS |
| Jack | INT8x2 | gemm | 24 | 64 | 32 | codes; X u, W s; sums 19 bits; shift 9; 0 clamped | 49152 | 454 | PASS | PASS |
| Jack | INT8x2 | matmul | 24 | 32 | 16 | codes; X s, W s; sums 18 bits; shift 2; 0 clamped | 12288 | 146 | PASS | PASS |
| Jack | INT4x4 | matmul | 24 | 64 | 16 | normal; X u, W s; sums 9 bits; shift 0; 0 clamped | 24576 | 146 | PASS | PASS |
| Jack | INT8x2 | gemm | 1 | 4 | 1 | hand; X s, W s; sums 10 bits; shift 2; 0 clamped | 4 | 72 | PASS | PASS |
| Jack, jack_fmt forced to 0 | E4M3x2 | gemm | 24 | 32 | 16 | normal | 12288 | 160 | FAIL | FAIL |
| Jack, jack_fmt forced to 2 | E4M3x2 | gemm | 24 | 32 | 16 | normal | 12288 | 160 | FAIL | FAIL |
| Jack, jack_fmt forced to 1 | E5M2x2 | gemm | 24 | 32 | 16 | normal | 12288 | 160 | FAIL | FAIL |
| Jack, jack_fmt forced to 0 | INT8x2 | gemm | 24 | 32 | 16 | codes; X s, W s; sums 19 bits; shift 3; 0 clamped | 12288 | 160 | FAIL | FAIL |
| Jack, jack_fmt forced to 4 | INT8x2 | gemm | 24 | 32 | 16 | codes; X s, W s; sums 19 bits; shift 3; 0 clamped | 12288 | 160 | FAIL | FAIL |
| Jack, jack_fmt forced to 3 | INT4x4 | gemm | 24 | 64 | 16 | codes; X s, W s; sums 17 bits; shift 1; 0 clamped | 24576 | 160 | FAIL | FAIL |
| Jack, X signedness forced to 0 | INT8x2 | gemm | 24 | 32 | 16 | codes; X s, W s; sums 19 bits; shift 3; 0 clamped | 12288 | 160 | FAIL | FAIL |

unexpected results: 0

## Stall probability 0.25

| Path | Format | Op | M | N | K | Data | MACs | Cycles | Expected | Result |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FMA | FP16 | gemm | 1 | 1 | 1 | - | 1 | 599 | PASS | PASS |
| FMA | FP16 | gemm | 1 | 16 | 1 | - | 16 | 599 | PASS | PASS |
| FMA | FP16 | gemm | 2 | 24 | 8 | - | 384 | 795 | PASS | PASS |
| FMA | FP16 | gemm | 4 | 32 | 4 | - | 512 | 932 | PASS | PASS |
| FMA | FP16 | gemm | 12 | 16 | 16 | - | 3072 | 1231 | PASS | PASS |
| FMA | FP16 | gemm | 12 | 30 | 15 | - | 5400 | 1867 | PASS | PASS |
| FMA | FP16 | gemm | 16 | 16 | 13 | - | 3328 | 1291 | PASS | PASS |
| FMA | FP16 | gemm | 16 | 32 | 33 | - | 16896 | 5551 | PASS | PASS |
| FMA | FP16 | gemm | 17 | 17 | 17 | - | 4913 | 4437 | PASS | PASS |
| FMA | FP16 | gemm | 24 | 16 | 16 | - | 6144 | 1866 | PASS | PASS |
| FMA | FP16 | gemm | 24 | 20 | 32 | - | 15360 | 4793 | PASS | PASS |
| FMA | FP16 | gemm | 32 | 48 | 25 | - | 38400 | 10233 | PASS | PASS |
| FMA | FP16 | gemm | 33 | 33 | 33 | - | 35937 | 16050 | PASS | PASS |
| FMA | FP16 | gemm | 48 | 48 | 48 | - | 110592 | 21882 | PASS | PASS |
| Jack | E4M3x2 | gemm | 1 | 2 | 1 | normal | 2 | 599 | PASS | PASS |
| Jack | E5M2x2 | gemm | 1 | 2 | 1 | wide | 2 | 599 | PASS | PASS |
| Jack | E5M2x2 | gemm | 1 | 32 | 1 | wide | 32 | 599 | PASS | PASS |
| Jack | E4M3x2 | gemm | 1 | 32 | 1 | codes | 32 | 599 | PASS | PASS |
| Jack | E4M3x2 | gemm | 2 | 48 | 8 | codes | 768 | 795 | PASS | PASS |
| Jack | E5M2x2 | gemm | 2 | 48 | 8 | normal | 768 | 795 | PASS | PASS |
| Jack | E5M2x2 | gemm | 4 | 64 | 4 | normal | 1024 | 932 | PASS | PASS |
| Jack | E4M3x2 | gemm | 4 | 64 | 4 | wide | 1024 | 932 | PASS | PASS |
| Jack | E4M3x2 | gemm | 12 | 32 | 16 | wide | 6144 | 1231 | PASS | PASS |
| Jack | E5M2x2 | gemm | 12 | 32 | 16 | codes | 6144 | 1231 | PASS | PASS |
| Jack | E5M2x2 | gemm | 12 | 60 | 15 | codes | 10800 | 1867 | PASS | PASS |
| Jack | E4M3x2 | gemm | 12 | 60 | 15 | normal | 10800 | 1867 | PASS | PASS |
| Jack | E4M3x2 | gemm | 16 | 32 | 13 | normal | 6656 | 1291 | PASS | PASS |
| Jack | E5M2x2 | gemm | 16 | 32 | 13 | wide | 6656 | 1291 | PASS | PASS |
| Jack | E5M2x2 | gemm | 16 | 64 | 33 | wide | 33792 | 5551 | PASS | PASS |
| Jack | E4M3x2 | gemm | 16 | 64 | 33 | codes | 33792 | 5551 | PASS | PASS |
| Jack | E4M3x2 | gemm | 17 | 34 | 17 | codes | 9826 | 4437 | PASS | PASS |
| Jack | E5M2x2 | gemm | 17 | 34 | 17 | normal | 9826 | 4437 | PASS | PASS |
| Jack | E5M2x2 | gemm | 24 | 32 | 16 | normal | 12288 | 1866 | PASS | PASS |
| Jack | E4M3x2 | gemm | 24 | 32 | 16 | wide | 12288 | 1866 | PASS | PASS |
| Jack | E4M3x2 | gemm | 24 | 40 | 32 | wide | 30720 | 4793 | PASS | PASS |
| Jack | E5M2x2 | gemm | 24 | 40 | 32 | codes | 30720 | 4793 | PASS | PASS |
| Jack | E5M2x2 | gemm | 32 | 96 | 25 | codes | 76800 | 10233 | PASS | PASS |
| Jack | E4M3x2 | gemm | 32 | 96 | 25 | normal | 76800 | 10233 | PASS | PASS |
| Jack | E4M3x2 | gemm | 33 | 66 | 33 | normal | 71874 | 16050 | PASS | PASS |
| Jack | E5M2x2 | gemm | 33 | 66 | 33 | wide | 71874 | 16050 | PASS | PASS |
| Jack | E5M2x2 | gemm | 48 | 96 | 48 | wide | 221184 | 21882 | PASS | PASS |
| Jack | E4M3x2 | gemm | 48 | 96 | 48 | codes | 221184 | 21882 | PASS | PASS |
| Jack | E4M3x2 | matmul | 24 | 32 | 16 | normal | 12288 | 1479 | PASS | PASS |
| Jack | E5M2x2 | matmul | 24 | 32 | 16 | wide | 12288 | 1479 | PASS | PASS |
| Jack | E4M3x2 | gemm | 1 | 4 | 1 | hand | 4 | 599 | PASS | PASS |
| Jack | INT8x2 | gemm | 1 | 2 | 1 | normal; X s, W s; sums 13 bits; shift 0; 0 clamped | 2 | 599 | PASS | PASS |
| Jack | INT4x4 | gemm | 1 | 4 | 1 | codes; X u, W s; sums 16 bits; shift 0; 0 clamped | 4 | 599 | PASS | PASS |
| Jack | INT8x2 | gemm | 1 | 32 | 1 | codes; X u, W s; sums 18 bits; shift 2; 0 clamped | 32 | 600 | PASS | PASS |
| Jack | INT4x4 | gemm | 1 | 64 | 1 | normal; X s, W u; sums 13 bits; shift 0; 0 clamped | 64 | 599 | PASS | PASS |
| Jack | INT8x2 | gemm | 2 | 48 | 8 | normal; X s, W u; sums 16 bits; shift 0; 0 clamped | 768 | 795 | PASS | PASS |
| Jack | INT4x4 | gemm | 2 | 96 | 8 | codes; X u, W u; sums 17 bits; shift 1; 0 clamped | 1536 | 795 | PASS | PASS |
| Jack | INT8x2 | gemm | 4 | 64 | 4 | codes; X u, W u; sums 22 bits; shift 6; 0 clamped | 1024 | 933 | PASS | PASS |
| Jack | INT4x4 | gemm | 4 | 128 | 4 | normal; X s, W s; sums 13 bits; shift 0; 0 clamped | 2048 | 932 | PASS | PASS |
| Jack | INT8x2 | gemm | 12 | 32 | 16 | normal; X s, W s; sums 16 bits; shift 0; 0 clamped | 6144 | 1231 | PASS | PASS |
| Jack | INT4x4 | gemm | 12 | 64 | 16 | codes; X u, W s; sums 16 bits; shift 0; 0 clamped | 12288 | 1231 | PASS | PASS |
| Jack | INT8x2 | gemm | 12 | 60 | 15 | codes; X u, W s; sums 19 bits; shift 3; 0 clamped | 10800 | 1866 | PASS | PASS |
| Jack | INT4x4 | gemm | 12 | 120 | 15 | normal; X s, W u; sums 14 bits; shift 0; 0 clamped | 21600 | 1867 | PASS | PASS |
| Jack | INT8x2 | gemm | 16 | 32 | 13 | normal; X s, W u; sums 16 bits; shift 0; 0 clamped | 6656 | 1291 | PASS | PASS |
| Jack | INT4x4 | gemm | 16 | 64 | 13 | codes; X u, W u; sums 17 bits; shift 1; 0 clamped | 13312 | 1291 | PASS | PASS |
| Jack | INT8x2 | gemm | 16 | 64 | 33 | codes; X u, W u; sums 22 bits; shift 6; 0 clamped | 33792 | 5552 | PASS | PASS |
| Jack | INT4x4 | gemm | 16 | 128 | 33 | normal; X s, W s; sums 14 bits; shift 0; 0 clamped | 67584 | 5551 | PASS | PASS |
| Jack | INT8x2 | gemm | 17 | 34 | 17 | normal; X s, W s; sums 16 bits; shift 0; 0 clamped | 9826 | 4437 | PASS | PASS |
| Jack | INT4x4 | gemm | 17 | 68 | 17 | codes; X u, W s; sums 17 bits; shift 1; 0 clamped | 19652 | 4437 | PASS | PASS |
| Jack | INT8x2 | gemm | 24 | 32 | 16 | codes; X u, W s; sums 19 bits; shift 3; 0 clamped | 12288 | 1867 | PASS | PASS |
| Jack | INT4x4 | gemm | 24 | 64 | 16 | normal; X s, W u; sums 14 bits; shift 0; 0 clamped | 24576 | 1866 | PASS | PASS |
| Jack | INT8x2 | gemm | 24 | 40 | 32 | normal; X s, W u; sums 17 bits; shift 1; 0 clamped | 30720 | 4793 | PASS | PASS |
| Jack | INT4x4 | gemm | 24 | 80 | 32 | codes; X u, W u; sums 17 bits; shift 1; 0 clamped | 61440 | 4793 | PASS | PASS |
| Jack | INT8x2 | gemm | 32 | 96 | 25 | codes; X u, W u; sums 22 bits; shift 6; 0 clamped | 76800 | 10232 | PASS | PASS |
| Jack | INT4x4 | gemm | 32 | 192 | 25 | normal; X s, W s; sums 14 bits; shift 0; 0 clamped | 153600 | 10233 | PASS | PASS |
| Jack | INT8x2 | gemm | 33 | 66 | 33 | normal; X s, W s; sums 17 bits; shift 1; 0 clamped | 71874 | 16050 | PASS | PASS |
| Jack | INT4x4 | gemm | 33 | 132 | 33 | codes; X u, W s; sums 17 bits; shift 1; 0 clamped | 143748 | 16050 | PASS | PASS |
| Jack | INT8x2 | gemm | 48 | 96 | 48 | codes; X u, W s; sums 20 bits; shift 4; 0 clamped | 221184 | 21881 | PASS | PASS |
| Jack | INT4x4 | gemm | 48 | 192 | 48 | normal; X s, W u; sums 14 bits; shift 0; 0 clamped | 442368 | 21882 | PASS | PASS |
| Jack | INT8x2 | gemm | 24 | 96 | 16 | codes; X s, W s; sums 19 bits; shift 0; 217 clamped | 36864 | 3902 | PASS | PASS |
| Jack | INT4x4 | gemm | 24 | 192 | 16 | codes; X u, W s; sums 17 bits; shift 0; 2 clamped | 73728 | 3902 | PASS | PASS |
| Jack | INT8x2 | gemm | 24 | 64 | 32 | codes; X u, W s; sums 19 bits; shift 9; 0 clamped | 49152 | 5552 | PASS | PASS |
| Jack | INT8x2 | matmul | 24 | 32 | 16 | codes; X s, W s; sums 18 bits; shift 2; 0 clamped | 12288 | 1480 | PASS | PASS |
| Jack | INT4x4 | matmul | 24 | 64 | 16 | normal; X u, W s; sums 9 bits; shift 0; 0 clamped | 24576 | 1479 | PASS | PASS |
| Jack | INT8x2 | gemm | 1 | 4 | 1 | hand; X s, W s; sums 10 bits; shift 2; 0 clamped | 4 | 600 | PASS | PASS |
| Jack, jack_fmt forced to 0 | E4M3x2 | gemm | 24 | 32 | 16 | normal | 12288 | 1866 | FAIL | FAIL |
| Jack, jack_fmt forced to 2 | E4M3x2 | gemm | 24 | 32 | 16 | normal | 12288 | 1866 | FAIL | FAIL |
| Jack, jack_fmt forced to 1 | E5M2x2 | gemm | 24 | 32 | 16 | normal | 12288 | 1866 | FAIL | FAIL |
| Jack, jack_fmt forced to 0 | INT8x2 | gemm | 24 | 32 | 16 | codes; X s, W s; sums 19 bits; shift 3; 0 clamped | 12288 | 1867 | FAIL | FAIL |
| Jack, jack_fmt forced to 4 | INT8x2 | gemm | 24 | 32 | 16 | codes; X s, W s; sums 19 bits; shift 3; 0 clamped | 12288 | 1867 | FAIL | FAIL |
| Jack, jack_fmt forced to 3 | INT4x4 | gemm | 24 | 64 | 16 | codes; X s, W s; sums 17 bits; shift 1; 0 clamped | 24576 | 1866 | FAIL | FAIL |
| Jack, X signedness forced to 0 | INT8x2 | gemm | 24 | 32 | 16 | codes; X s, W s; sums 19 bits; shift 3; 0 clamped | 12288 | 1867 | FAIL | FAIL |

unexpected results: 0
