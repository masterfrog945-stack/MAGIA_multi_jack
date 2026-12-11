"""Test vectors for the GVSoC port of the Jack-style unit (one 16-bit element per step).

Each line: kind fmt xs ws x w acc expected   (hex fields)
  kind = step:    fmt 1/2 (FP8 E4M3/E5M2, acc and expected FP16) or
                  3/4 (INT8/INT4, acc and expected INT32 patterns)
  kind = requant: x = shift, acc = INT32 pattern, expected = INT16 pattern
Expected values come from the bit-exact Python models (jack_fp8 with the RTL's 42-bit
window, jack_unit_any for the integer modes) and from the output-stage formula.

usage: python3 gen_port_vectors.py OUT
"""

import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model"))

from jack_fp8_model import MODE_FP8_E4M3, MODE_FP8_E5M2, jack_fp8, jack_unit_any  # noqa: E402
from jack_int_model import MODE_INT4, MODE_INT8  # noqa: E402

MODE = {1: MODE_FP8_E4M3, 2: MODE_FP8_E5M2, 3: MODE_INT8, 4: MODE_INT4}


def requant(acc, shift):
    r = (acc + ((1 << (shift - 1)) if shift else 0)) >> shift
    return max(-32768, min(32767, r)) & 0xFFFF


def to_s32(v):
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v >> 31 else v


def main():
    rng = random.Random(11)
    lines = []
    accs16 = [0x0000, 0x8000, 0x3C00, 0xBC00, 0x0001, 0x7BFF, 0x7C00, 0x7E00]
    # FP8: every (x lane 0, w lane 0) pair with several accumulators, lane 1 = 0
    for fmt in (1, 2):
        for xb in range(256):
            for wb in range(256):
                acc = accs16[(xb * 7 + wb) % len(accs16)]
                lines.append(("step", fmt, 0, 0, xb, wb, acc, jack_fp8(xb, wb, MODE[fmt], acc)))
        # random whole elements and accumulators
        for _ in range(60000):
            x, w, acc = rng.getrandbits(16), rng.getrandbits(16), rng.getrandbits(16)
            lines.append(("step", fmt, 0, 0, x, w, acc, jack_fp8(x, w, MODE[fmt], acc)))
    # Integers: random elements, signedness and accumulators (including near the INT32 edges)
    for fmt in (3, 4):
        for _ in range(60000):
            xs, ws = rng.getrandbits(1), rng.getrandbits(1)
            x, w = rng.getrandbits(16), rng.getrandbits(16)
            acc = rng.choice([rng.getrandbits(32), rng.getrandbits(12), 0x7FFFFFFF, 0x80000000])
            exp = jack_unit_any(x, w, MODE[fmt], bool(xs), bool(ws), acc)
            lines.append(("step", fmt, xs, ws, x, w, acc, exp))
    # Output stage
    for _ in range(60000):
        shift = rng.randrange(32)
        acc = rng.choice([rng.getrandbits(32), rng.getrandbits(20), 0x7FFFFFFF, 0x80000000])
        lines.append(("requant", 0, 0, 0, shift, 0, acc, requant(to_s32(acc), shift)))
    with open(sys.argv[1], "w") as f:
        for kind, fmt, xs, ws, x, w, acc, exp in lines:
            f.write(f"{kind} {fmt} {xs} {ws} {x:x} {w:x} {acc:x} {exp:x}\n")
    print(f"{len(lines)} vectors written to {sys.argv[1]}")


if __name__ == "__main__":
    main()
