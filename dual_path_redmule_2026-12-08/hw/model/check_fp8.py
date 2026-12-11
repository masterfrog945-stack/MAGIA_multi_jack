"""Check the FP8 modes of the model against the independent exact reference.

usage: python3 check_fp8.py

* E4M3 with the default 42-bit window must equal the exact, correctly rounded result.
* E5M2 needs a 66-bit window to be exact; it is checked at 66 bits here, and the effect
  of the default window is measured by fp8_window_study.py.
"""

import functools
import random

import fp_reference as ref
from jack_fp8_model import FP_WINDOW, MODE_FP8_E4M3, MODE_FP8_E5M2, jack_fp8

ref.fp8_value = functools.lru_cache(maxsize=None)(ref.fp8_value)
ref.fp16_value = functools.lru_cache(maxsize=None)(ref.fp16_value)

EXACT_WINDOW = {MODE_FP8_E4M3: FP_WINDOW, MODE_FP8_E5M2: 66}
ACCS = [0x0000, 0x8000, 0x3C00, 0xC100, 0x0001, 0x8001, 0x7BFF, 0xFBFF]


def same(x, w, mode, acc):
    got = jack_fp8(x, w, mode, acc, EXACT_WINDOW[mode])
    exp = ref.dot_reference(x, w, mode == MODE_FP8_E5M2, acc)
    assert got == exp, (hex(x), hex(w), mode, hex(acc), hex(got), hex(exp))


def main():
    rng = random.Random(3)
    for mode, name in ((MODE_FP8_E4M3, "E4M3"), (MODE_FP8_E5M2, "E5M2")):
        n = 0
        # Every pair of FP8 codes in one product slot, with several partial sums.
        for acc in ACCS:
            for a in range(256):
                for b in range(256):
                    same(a, b, mode, acc)
                    n += 1
        # One product in a random slot, others zero.
        for _ in range(20_000):
            slot = rng.randrange(16)
            same(rng.randrange(256) << (8 * slot), rng.randrange(256) << (8 * slot), mode,
                 rng.getrandbits(16))
            n += 1
        # Full random operands and partial sums, special values included.
        for _ in range(30_000):
            same(rng.getrandbits(128), rng.getrandbits(128), mode, rng.getrandbits(16))
            n += 1
        # Finite codes only, small magnitudes mixed with large ones: cancellation cases.
        finite = [c for c in range(256) if not isinstance(ref.fp8_value(c, mode == MODE_FP8_E5M2)[0], str)]
        for _ in range(30_000):
            x = sum(rng.choice(finite) << (8 * k) for k in range(16))
            w = sum(rng.choice(finite) << (8 * k) for k in range(16))
            same(x, w, mode, rng.choice(ACCS + [rng.getrandbits(15) | (rng.getrandbits(1) << 15)]))
            n += 1
        print(f"FP8 {name}: {n} cases equal to the exact reference (window {EXACT_WINDOW[mode]})")

    # Hand-checkable example: 1.5*2.0 + (-0.5)*0.75 + 1.0 = 3.625 -> FP16 0x4340.
    x = 0x3C | (0xB0 << 8)
    w = 0x40 | (0x34 << 8)
    assert jack_fp8(x, w, MODE_FP8_E4M3, 0x3C00) == 0x4340
    print("worked example 1.5*2 - 0.5*0.75 + 1 = 3.625 -> 0x4340: OK")


if __name__ == "__main__":
    main()
