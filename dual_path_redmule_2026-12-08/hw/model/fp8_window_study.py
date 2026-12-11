"""How much accuracy does a narrower FP8 alignment window cost?

For each FP8 format and window width W, run 16-product sums with an FP16 partial sum and
compare with the exact, correctly rounded result (E4M3: 42-bit window, E5M2: 66-bit window,
both verified against fp_reference.py by check_fp8.py).

Two kinds of data:
* network-like: activations ~ N(0, 1), weights ~ N(0, 0.5), partial sums ~ N(0, 4),
  quantized to the nearest FP8 / FP16 value;
* random codes: every finite FP8 code equally likely (very wide dynamic range).

Reported per case: share of results that differ from the exact result, and the largest
error in units of the exact result's FP16 spacing (ulp).
usage: python3 fp8_window_study.py
"""

import bisect
import math
import random
import struct

from fp_reference import fp8_value
from jack_fp8_model import MODE_FP8_E4M3, MODE_FP8_E5M2, jack_fp8

SAMPLES = 20_000
EXACT = {MODE_FP8_E4M3: 42, MODE_FP8_E5M2: 66}
WINDOWS = {MODE_FP8_E4M3: [42, 32, 24, 20, 16, 12], MODE_FP8_E5M2: [66, 42, 32, 24, 20, 16, 12]}


def fp16_float(bits):
    return struct.unpack("<e", bits.to_bytes(2, "little"))[0]


def fp16_bits(value):
    return int.from_bytes(struct.pack("<e", value), "little")


def ulp16(value):
    """Spacing of FP16 values at value: 2^(floor(log2|value|) - 10), at least 2^-24."""
    a = abs(value)
    if a < 2.0 ** -14:
        return 2.0 ** -24
    _, exp = math.frexp(a)          # a = m * 2^exp with 0.5 <= m < 1
    return 2.0 ** (exp - 1 - 10)


def finite_table(e5m2):
    pairs = []
    for c in range(256):
        v, _ = fp8_value(c, e5m2)
        if not isinstance(v, str):
            pairs.append((float(v), c))
    pairs.sort()
    return [p[0] for p in pairs], [p[1] for p in pairs]


def quantize(x, vals, codes):
    i = bisect.bisect_left(vals, x)
    if i == 0:
        return codes[0]
    if i == len(vals):
        return codes[-1]
    return codes[i] if vals[i] - x < x - vals[i - 1] else codes[i - 1]


def run(mode, data, rng):
    e5m2 = mode == MODE_FP8_E5M2
    vals, codes = finite_table(e5m2)
    finite = codes
    samples = []
    for _ in range(SAMPLES):
        if data == "network-like":
            x = [quantize(rng.gauss(0, 1.0), vals, codes) for _ in range(16)]
            w = [quantize(rng.gauss(0, 0.5), vals, codes) for _ in range(16)]
            acc = fp16_bits(rng.gauss(0, 4.0))
        else:
            x = [rng.choice(finite) for _ in range(16)]
            w = [rng.choice(finite) for _ in range(16)]
            acc = rng.getrandbits(15) % 0x7C00 | (rng.getrandbits(1) << 15)
        xb = sum(c << (8 * k) for k, c in enumerate(x))
        wb = sum(c << (8 * k) for k, c in enumerate(w))
        samples.append((xb, wb, acc))
    exact = [jack_fp8(xb, wb, mode, acc, EXACT[mode]) for xb, wb, acc in samples]
    rows = []
    for window in WINDOWS[mode]:
        diff, worst = 0, 0.0
        for (xb, wb, acc), ex in zip(samples, exact):
            got = jack_fp8(xb, wb, mode, acc, window)
            if got != ex:
                diff += 1
                fe, fg = fp16_float(ex), fp16_float(got)
                if fe != fe or fg != fg or abs(fe) == float("inf") or abs(fg) == float("inf"):
                    worst = float("inf")
                else:
                    worst = max(worst, abs(fg - fe) / ulp16(fe))
        rows.append((window, 100.0 * diff / SAMPLES, worst))
    return rows


def main():
    rng = random.Random(5)
    print("| Format | Data | Window (bits) | Results that differ from exact | Largest error (ulp) |")
    print("| --- | --- | --- | --- | --- |")
    for mode, name in ((MODE_FP8_E4M3, "E4M3"), (MODE_FP8_E5M2, "E5M2")):
        for data in ("network-like", "random codes"):
            for window, share, worst in run(mode, data, rng):
                print(f"| {name} | {data} | {window} | {share:.2f}% | {worst:.1f} |")


if __name__ == "__main__":
    main()
