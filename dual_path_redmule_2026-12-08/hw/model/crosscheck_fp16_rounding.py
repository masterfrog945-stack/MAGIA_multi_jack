"""Cross-check the exact FP16 rounding of fp_reference.py against NumPy.

NumPy converts float64 to float16 with one round-to-nearest-even, so for values that are
exact in float64 it is a third, independent implementation.
usage: <python with numpy> crosscheck_fp16_rounding.py
"""

import os
import random
import sys
from fractions import Fraction

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fp_reference import fp16_from_fraction  # noqa: E402


def np_bits(q):
    with np.errstate(over="ignore"):              # overflow to infinity is expected
        return int(np.array(float(q), dtype=np.float64).astype(np.float16).view(np.uint16))


def fp16_exact(h):
    return Fraction(*float(np.array(h, dtype=np.uint16).view(np.float16)).as_integer_ratio())


def main():
    rng = random.Random(4)
    n = 0
    for _ in range(200_000):
        m = rng.getrandbits(rng.randint(1, 40)) or 1
        q = Fraction(m) * Fraction(2) ** rng.randint(-60, 20)
        q = -q if rng.getrandbits(1) else q
        assert fp16_from_fraction(q) == np_bits(q), q
        n += 1
    # Exact midpoints between neighbouring FP16 values: ties to even.
    for h in range(0x0000, 0x7BFF):
        mid = (fp16_exact(h) + fp16_exact(h + 1)) / 2
        assert fp16_from_fraction(mid) == np_bits(mid), (h, mid)
        n += 1
    print(f"FP16 rounding: {n} cases equal to NumPy")


if __name__ == "__main__":
    main()
