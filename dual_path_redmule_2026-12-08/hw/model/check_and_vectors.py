"""Check the Jack-style model against plain integer arithmetic and write RTL test vectors.

usage:
    python3 check_and_vectors.py check            # exhaustive + random checks of the model
    python3 check_and_vectors.py vectors OUTFILE  # vectors for the Verilator testbench

Vector file format, one test per line (hex, no prefix):
    mode x_signed w_signed x_bits(32) w_bits(32) acc_in(8) expected(8)
mode: 0 = INT8 (4 products), 1 = INT4 (16 products),
      2 = FP8 E4M3, 3 = FP8 E5M2 (16 products, FP16 partial sum in the low 16 bits).
FP8 expectations use the default 42-bit alignment window of the RTL.
"""

import random
import sys

from jack_fp8_model import MODE_FP8_E4M3, MODE_FP8_E5M2, jack_unit_any
from jack_int_model import (MODE_INT4, MODE_INT8, jack_unit, pack, reference,
                            gemm_row, to_signed)

SIGN_COMBOS = [(True, True), (True, False), (False, True), (False, False)]


def check():
    rng = random.Random(1)
    n = 0

    # INT8: every pair of byte values in every product slot, all signedness combos.
    for xs, ws in SIGN_COMBOS:
        for slot in range(4):
            for a in range(256):
                for b in range(256):
                    xb = a << (8 * slot)
                    wb = b << (8 * slot)
                    got = jack_unit(xb, wb, MODE_INT8, xs, ws, 0)
                    exp = reference(xb, wb, MODE_INT8, xs, ws, 0)
                    assert got == exp, (slot, a, b, xs, ws, got, exp)
                    n += 1
    print(f"INT8 exhaustive per slot: {n} cases OK")

    # INT4: every pair of nibble values in every slot, all signedness combos.
    m = 0
    for xs, ws in SIGN_COMBOS:
        for slot in range(16):
            for a in range(16):
                for b in range(16):
                    xb = a << (4 * slot)
                    wb = b << (4 * slot)
                    assert jack_unit(xb, wb, MODE_INT4, xs, ws, 0) == \
                        reference(xb, wb, MODE_INT4, xs, ws, 0)
                    m += 1
    print(f"INT4 exhaustive per slot: {m} cases OK")

    # Random full operand words and random accumulator inputs (wrap-around included).
    r = 0
    for _ in range(200_000):
        mode = rng.choice([MODE_INT8, MODE_INT4])
        xs, ws = rng.choice(SIGN_COMBOS)
        xb = rng.getrandbits(64)
        wb = rng.getrandbits(64)
        acc = to_signed(rng.getrandbits(32), 32)
        assert jack_unit(xb, wb, mode, xs, ws, acc) == reference(xb, wb, mode, xs, ws, acc)
        r += 1
    print(f"random full words: {r} cases OK")

    # A chained dot product the way a RedMulE row would run it (K = 576, worst case).
    k = 576
    x = [-128] * k
    w = [-128] * k
    assert gemm_row(x, [w], MODE_INT8) == [128 * 128 * k]
    x4 = [-8] * k
    w4 = [-8] * k
    assert gemm_row(x4, [w4], MODE_INT4) == [64 * k]
    for _ in range(200):
        mode = rng.choice([MODE_INT8, MODE_INT4])
        lo, hi = (-128, 127) if mode == MODE_INT8 else (-8, 7)
        x = [rng.randint(lo, hi) for _ in range(64)]
        w = [rng.randint(lo, hi) for _ in range(64)]
        assert gemm_row(x, [w], mode) == [sum(a * b for a, b in zip(x, w))]
    print("chained dot products (K = 576 worst case, random K = 64): OK")


def corner_cases():
    cases = []
    for mode, width, count in ((MODE_INT8, 8, 4), (MODE_INT4, 4, 16)):
        lo, hi = -(1 << (width - 1)), (1 << (width - 1)) - 1
        umax = (1 << width) - 1
        for xs, ws in SIGN_COMBOS:
            for xv in {lo, hi, -1, 0, 1, umax}:
                for wv in {lo, hi, -1, 0, 1, umax}:
                    xb = pack([xv] * count, width)
                    wb = pack([wv] * count, width)
                    for acc in (0, 0x7FFFFFFF, -0x80000000, -1, 12345):
                        cases.append((mode, xs, ws, xb, wb, acc))
    return cases


def vectors(path):
    rng = random.Random(2)
    tests = corner_cases()
    # INT8 slot 0, every byte pair, signed x signed and unsigned x signed.
    for xs, ws in ((True, True), (False, True)):
        for a in range(256):
            for b in range(256):
                tests.append((MODE_INT8, xs, ws, a, b, 0))
    # INT4, every nibble pair in every slot, all signedness combos.
    for xs, ws in SIGN_COMBOS:
        for slot in range(16):
            for a in range(16):
                for b in range(16):
                    tests.append((MODE_INT4, xs, ws, a << (4 * slot), b << (4 * slot), 0))
    # Random.
    for _ in range(50_000):
        mode = rng.choice([MODE_INT8, MODE_INT4])
        xs, ws = rng.choice(SIGN_COMBOS)
        tests.append((mode, xs, ws, rng.getrandbits(64), rng.getrandbits(64),
                      to_signed(rng.getrandbits(32), 32)))
    for t in tests:
        mode, xs, ws, xb, wb, acc = t
        assert jack_unit(xb, wb, mode, xs, ws, acc) == reference(xb, wb, mode, xs, ws, acc)
    n_int = len(tests)

    # FP8 modes: special values, every code pair in slot 0, single products in random
    # slots, full random words, and finite-only words.
    specials = {MODE_FP8_E4M3: [0x00, 0x80, 0x7F, 0xFF, 0x7E, 0xFE, 0x01, 0x81, 0x08, 0x38],
                MODE_FP8_E5M2: [0x00, 0x80, 0x7C, 0xFC, 0x7D, 0xFF, 0x7B, 0xFB, 0x01, 0x81, 0x3C]}
    accs = [0x0000, 0x8000, 0x3C00, 0xBC00, 0x7BFF, 0xFBFF, 0x0001, 0x7C00, 0xFC00, 0x7E00]
    for mode in (MODE_FP8_E4M3, MODE_FP8_E5M2):
        for a in specials[mode]:
            for b in specials[mode]:
                for acc in accs:
                    tests.append((mode, False, False, a | (0x38 << 8), b | (0x38 << 8), acc))
        for acc in (0x0000, 0x3C00):
            for a in range(256):
                for b in range(256):
                    tests.append((mode, False, False, a, b, acc))
        for _ in range(10_000):
            slot = rng.randrange(16)
            tests.append((mode, False, False, rng.randrange(256) << (8 * slot),
                          rng.randrange(256) << (8 * slot), rng.getrandbits(16)))
        for _ in range(40_000):
            tests.append((mode, False, False, rng.getrandbits(128), rng.getrandbits(128),
                          rng.getrandbits(16)))
        finite = [c for c in range(256)
                  if (mode == MODE_FP8_E4M3 and (c & 0x7F) != 0x7F)
                  or (mode == MODE_FP8_E5M2 and (c & 0x7C) != 0x7C)]
        for _ in range(20_000):
            tests.append((mode, False, False, sum(rng.choice(finite) << (8 * k) for k in range(16)),
                          sum(rng.choice(finite) << (8 * k) for k in range(16)), rng.getrandbits(16)))

    with open(path, "w") as f:
        for mode, xs, ws, xb, wb, acc in tests:
            exp = jack_unit_any(xb, wb, mode, xs, ws, acc)
            f.write(f"{mode} {int(xs)} {int(ws)} {xb:032x} {wb:032x} "
                    f"{acc & 0xFFFFFFFF:08x} {exp & 0xFFFFFFFF:08x}\n")
    print(f"wrote {len(tests)} vectors to {path} ({n_int} integer, {len(tests) - n_int} FP8)")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "check":
        check()
    elif len(sys.argv) >= 3 and sys.argv[1] == "vectors":
        vectors(sys.argv[2])
    else:
        print(__doc__)
        sys.exit(1)
