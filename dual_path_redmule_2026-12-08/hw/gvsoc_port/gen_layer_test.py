"""Write test.h for test_jack_gemm with ResNet-8's convolution GEMMs (same-layer latency).

The per-tile GEMM of each convolution (MAGIA naming M x K x N = output channels x reduction x
output columns; node 6 has node 3's shape and is left out) runs in FP16, FP8 E4M3, INT8 and
INT4 (one, two, two and four values per 16-bit element). Outputs are still checked bit for bit
against the golden models of gen_sdk_test.py; GVSoC's RedMulE trace gives each job's cycles.

usage: python3 gen_layer_test.py OUT_TEST_H     (needs NumPy, like gen_sdk_test.py)
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gen_sdk_test as base  # noqa: E402

# node, M (output channels), K (reduction, values), N (output columns of one tile)
LAYERS = [(0, 16, 32, 256), (3, 16, 144, 256), (10, 32, 16, 64), (11, 32, 144, 64),
          (14, 32, 288, 64), (18, 64, 32, 16), (19, 64, 288, 16), (22, 64, 576, 16)]
# name, jack_fmt code (0 = FP16 FMA path)
FORMATS = [("fp16", 0), ("e4m3", 1), ("int8", 3), ("int4", 4)]


def main():
    # gen_sdk_test's case tuple: name, fmt, M, N (reduction values), K (columns), data, xs, ws, shift
    base.CASES = [(f"L{node} {name} {m}x{k}x{n}", fmt, m, k, n, "normal",
                   int(fmt >= 3), int(fmt >= 3), None)
                  for node, m, k, n in LAYERS for name, fmt in FORMATS]
    base.main()


if __name__ == "__main__":
    main()
