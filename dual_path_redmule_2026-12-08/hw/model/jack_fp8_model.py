"""Bit-exact model of the FP8 modes of the Jack-style unit.

Reproduces the floating-point technique of the Jack Unit (Noh et al., ISLPED 2025,
Sec. III-A2): the significands of the FP8 operands are multiplied on the same 4-bit
sub-multipliers as the integer modes, every product is shifted (aligned) to the largest
exponent, the aligned products are added as integers, and the sum is normalized and
rounded once.

One evaluation:

    acc_out = round_FP16( acc_in + sum_{k=0..15} x_k * w_k )

* x_k, w_k: 16 FP8 values each (byte k of the 128-bit operand words), E4M3 or E5M2.
* acc_in / acc_out: FP16 (low 16 bits of the 32-bit accumulator port), the partial sum
  that RedMulE passes from one compute element to the next.

Deviations from the paper, chosen for RedMulE:
* An FP16 accumulation input (Jack has none).
* Round to nearest, ties to even (Jack truncates). RedMulE's FP16 FMA also rounds this way.
* The alignment window is a parameter. With 42 bits nothing is ever shifted out in E4M3
  mode, so the result is the correctly rounded FP16 of the exact sum. Narrower windows
  drop low bits of small addends (truncation), which is where Jack saves area.

Special values:
* E4M3 (OCP FP8): no infinities; S.1111.111 is NaN.
* E5M2: exponent 31 is infinity (mantissa 0) or NaN.
* Any NaN, infinity times zero, or +inf plus -inf gives the FP16 quiet NaN 0x7E00.
* Otherwise an infinity gives an FP16 infinity with its sign; overflow rounds to infinity.
* An exact zero is +0, except when every addend is a zero with a minus sign (then -0).
"""

from jack_int_model import MODE_INT4, MODE_INT8, jack_unit as jack_int_unit, sub_products

MODE_FP8_E4M3 = 2
MODE_FP8_E5M2 = 3
FP_WINDOW = 42

FP16_QNAN = 0x7E00
FP16_INF = 0x7C00


def decode_fp8(byte, e5m2):
    """Return (kind, sign, sig4, exp) with value = (-1)^sign * sig4 * 2^(exp - 3).

    sig4 is the 4-bit significand with its hidden bit (E5M2's 3-bit significand gets a
    trailing 0), which is what a 4-bit sub-multiplier receives. kind: num, nan or inf.
    """
    sign = (byte >> 7) & 1
    if not e5m2:
        e, m = (byte >> 3) & 0xF, byte & 0x7
        if e == 0xF and m == 0x7:
            return "nan", sign, 0, 0
        return "num", sign, ((1 if e else 0) << 3) | m, (e - 7) if e else -6
    e, m = (byte >> 2) & 0x1F, byte & 0x3
    if e == 0x1F:
        return ("inf" if m == 0 else "nan"), sign, 0, 0
    return "num", sign, ((1 if e else 0) << 3) | (m << 1), (e - 15) if e else -14


def decode_fp16(half):
    """Return (kind, sign, sig11, exp) with value = (-1)^sign * sig11 * 2^(exp - 10)."""
    sign, e, m = (half >> 15) & 1, (half >> 10) & 0x1F, half & 0x3FF
    if e == 0x1F:
        return ("inf" if m == 0 else "nan"), sign, 0, 0
    return "num", sign, ((1 if e else 0) << 10) | m, (e - 15) if e else -14


def round_to_fp16(total, lsb_exp):
    """Round total * 2^lsb_exp (total: signed integer) to FP16, ties to even."""
    if total == 0:
        return 0x0000
    sign = 1 if total < 0 else 0
    mag = -total if sign else total
    lead = mag.bit_length() - 1 + lsb_exp       # exponent of the leading one
    exp = max(lead, -14)                        # FP16 subnormals share exponent -14
    drop = (exp - 10) - lsb_exp                 # bits below the 11-bit significand
    if drop > 0:
        kept = mag >> drop
        rem = mag & ((1 << drop) - 1)
        half = 1 << (drop - 1)
        if rem > half or (rem == half and kept & 1):
            kept += 1
    else:
        kept = mag << -drop
    if kept == 2048:                            # rounding carried into a new bit
        kept, exp = 1024, exp + 1
    if exp > 15:
        return (sign << 15) | FP16_INF
    if kept >= 1024:
        return (sign << 15) | ((exp + 15) << 10) | (kept - 1024)
    return (sign << 15) | kept                  # subnormal (or zero after rounding)


def jack_fp8(x_bits, w_bits, mode, acc_in, window=FP_WINDOW):
    """One evaluation in an FP8 mode. Returns the FP16 result bit pattern."""
    e5m2 = mode == MODE_FP8_E5M2
    xd = [decode_fp8((x_bits >> (8 * k)) & 0xFF, e5m2) for k in range(16)]
    wd = [decode_fp8((w_bits >> (8 * k)) & 0xFF, e5m2) for k in range(16)]
    ad = decode_fp16(acc_in & 0xFFFF)

    # Special values.
    nan = ad[0] == "nan"
    inf_signs = set()
    for (xk, xs, xsig, _), (wk, ws, wsig, _) in zip(xd, wd):
        if xk == "nan" or wk == "nan":
            nan = True
        elif xk == "inf" or wk == "inf":
            if (xk == "num" and xsig == 0) or (wk == "num" and wsig == 0):
                nan = True                      # infinity times zero
            else:
                inf_signs.add(xs ^ ws)
    if ad[0] == "inf":
        inf_signs.add(ad[1])
    if nan or len(inf_signs) > 1:
        return FP16_QNAN
    if inf_signs:
        return (inf_signs.pop() << 15) | FP16_INF

    # Technique 1 reused: the 16 significand products come from the same 4x4
    # sub-multipliers as INT4 mode (nibble k of x times nibble k of w, unsigned).
    sig_x = sum(d[2] << (4 * k) for k, d in enumerate(xd))
    sig_w = sum(d[2] << (4 * k) for k, d in enumerate(wd))
    pp = sub_products(sig_x, sig_w, MODE_INT4, False, False)

    # Addends: (sign, magnitude, exponent of the LSB, width of the magnitude field).
    terms = [(xd[k][1] ^ wd[k][1], pp[k], xd[k][3] + wd[k][3] - 6, 8) for k in range(16)]
    terms.append((ad[1], ad[2], ad[3] - 10, 11))

    nonzero = [t for t in terms if t[1]]
    if not nonzero:
        return 0x8000 if all(t[0] for t in terms) else 0x0000

    # Exponent extractor: the top of the largest addend sets the window.
    top = max(lsb + width for _, _, lsb, width in nonzero)
    lsb_exp = top - window

    # Alignment shift, then an integer sum (no rounding in between).
    total = 0
    for sign, mag, lsb, _ in terms:
        shift = lsb - lsb_exp
        aligned = mag << shift if shift >= 0 else mag >> -shift   # bits below the window are dropped
        total += -aligned if sign else aligned
    return round_to_fp16(total, lsb_exp)


def jack_unit_any(x_bits, w_bits, mode, x_signed, w_signed, acc_in, window=FP_WINDOW):
    """All four modes; returns the 32-bit accumulator port pattern."""
    if mode in (MODE_INT8, MODE_INT4):
        return jack_int_unit(x_bits, w_bits, mode, x_signed, w_signed, acc_in) & 0xFFFFFFFF
    return jack_fp8(x_bits, w_bits, mode, acc_in & 0xFFFF, window)
