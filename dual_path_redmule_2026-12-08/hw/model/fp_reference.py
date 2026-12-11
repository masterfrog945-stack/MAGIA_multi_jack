"""Independent exact reference for the FP8 modes.

Shares no code with jack_fp8_model.py: values are decoded straight from the format
definitions into exact fractions, summed exactly, and rounded to FP16 with an exact
round-to-nearest-even. It encodes the same rules for special values and zero signs.
"""

from fractions import Fraction


def fp8_value(byte, e5m2):
    """Return ('nan' | 'inf' | Fraction, sign)."""
    sign = byte >> 7
    if e5m2:
        e, m, bias, mbits = (byte >> 2) & 0x1F, byte & 0x3, 15, 2
        if e == 0x1F:
            return ("inf" if m == 0 else "nan"), sign
    else:
        e, m, bias, mbits = (byte >> 3) & 0xF, byte & 0x7, 7, 3
        if e == 0xF and m == 0x7:
            return "nan", sign
    if e == 0:
        v = Fraction(m, 1 << mbits) * Fraction(2) ** (1 - bias)
    else:
        v = (1 + Fraction(m, 1 << mbits)) * Fraction(2) ** (e - bias)
    return (-v if sign else v), sign


def fp16_value(half):
    sign, e, m = half >> 15, (half >> 10) & 0x1F, half & 0x3FF
    if e == 0x1F:
        return ("inf" if m == 0 else "nan"), sign
    v = Fraction(m, 1024) * Fraction(2) ** -14 if e == 0 else (1 + Fraction(m, 1024)) * Fraction(2) ** (e - 15)
    return (-v if sign else v), sign


def fp16_from_fraction(q):
    """Exact round-to-nearest-even of a fraction to FP16. Zero gives +0."""
    if q == 0:
        return 0x0000
    sign = 1 if q < 0 else 0
    a = -q if sign else q
    e = a.numerator.bit_length() - a.denominator.bit_length()
    while a >= Fraction(2) ** (e + 1):
        e += 1
    while a < Fraction(2) ** e:
        e -= 1
    e = max(e, -14)
    n = a / Fraction(2) ** (e - 10)
    k = n.numerator // n.denominator
    r = n - k
    if r > Fraction(1, 2) or (r == Fraction(1, 2) and k % 2 == 1):
        k += 1
    if k == 2048:
        k, e = 1024, e + 1
    if e > 15:
        return (sign << 15) | 0x7C00
    if k >= 1024:
        return (sign << 15) | ((e + 15) << 10) | (k - 1024)
    return (sign << 15) | k


def dot_reference(x_bits, w_bits, e5m2, acc_in):
    """FP16 result of acc_in + sum of 16 FP8 products, computed exactly."""
    xs = [fp8_value((x_bits >> (8 * k)) & 0xFF, e5m2) for k in range(16)]
    ws = [fp8_value((w_bits >> (8 * k)) & 0xFF, e5m2) for k in range(16)]
    acc, acc_sign = fp16_value(acc_in & 0xFFFF)

    nan = acc == "nan"
    inf_signs = set()
    if acc == "inf":
        inf_signs.add(acc_sign)
    exact = Fraction(0) if isinstance(acc, str) else acc
    zero_signs = [acc_sign] if not isinstance(acc, str) and acc == 0 else []
    all_zero = not isinstance(acc, str) and acc == 0
    for (xv, xsg), (wv, wsg) in zip(xs, ws):
        if xv == "nan" or wv == "nan":
            nan = True
        elif xv == "inf" or wv == "inf":
            other = wv if xv == "inf" else xv
            if not isinstance(other, str) and other == 0:
                nan = True
            else:
                inf_signs.add(xsg ^ wsg)
        else:
            p = xv * wv
            exact += p
            if p == 0:
                zero_signs.append(xsg ^ wsg)
            else:
                all_zero = False
    if nan or len(inf_signs) > 1:
        return 0x7E00
    if inf_signs:
        return (inf_signs.pop() << 15) | 0x7C00
    if all_zero:
        return 0x8000 if all(zero_signs) else 0x0000
    if exact == 0:
        return 0x0000
    return fp16_from_fraction(exact)
