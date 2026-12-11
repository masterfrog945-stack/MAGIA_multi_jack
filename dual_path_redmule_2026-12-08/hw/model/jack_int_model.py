"""Bit-exact model of a Jack-style precision-scalable integer MAC unit.

Reproduces the integer part of the Jack Unit (Noh et al., "Jack Unit: An Area-
and Energy-Efficient Multiply-Accumulate (MAC) Unit Supporting Diverse Data
Formats", ISLPED 2025):

* Sec. III-A1, precision-scalable multiplier: an 8-bit x 8-bit product is built
  from four 4-bit x 4-bit sub-multipliers; in 4-bit mode the same
  sub-multipliers compute independent 4-bit x 4-bit products.
* Sec. III-A3, "2D sub-word parallelism": sub-products that sit in the same
  position across the four products need the same shift, so they are summed
  first and shifted once.

Not reproduced: the floating-point modes (in-multiplier significand
alignment, Sec. III-A2) and the MX formats. FP16 stays on RedMulE's existing
FPnew datapath.

Deliberate deviations, needed to fit RedMulE:
* INT32 accumulation instead of Jack's single 16-bit output (an INT8 dot
  product over K = 576 needs about 25 bits).
* An accumulation input ``acc_in``: each RedMulE compute element adds the
  partial sum coming from its neighbour in the row.

One unit has 16 sub-multipliers. Per call it returns

    acc_in + sum_k x_k * w_k   (wrapped to 32-bit two's complement)

with 4 products in INT8 mode and 16 products in INT4 mode.

Operand words are 64-bit raw bit patterns:
* INT8 mode: bytes 0..3 hold the 4 operands, bits 63..32 are ignored.
* INT4 mode: nibbles 0..15 hold the 16 operands.
x_signed / w_signed select two's-complement or unsigned operands, so the
unit also covers unsigned activations after ReLU.
"""

MODE_INT8 = 0
MODE_INT4 = 1

ACC_BITS = 32


def to_signed(value, bits):
    """Interpret the low `bits` bits of value as a two's-complement number."""
    value &= (1 << bits) - 1
    return value - (1 << bits) if value >> (bits - 1) else value


def _nibble(word, index):
    return (word >> (4 * index)) & 0xF


def _ext5(nib, signed):
    """Extend a 4-bit field to the 5-bit signed operand of a sub-multiplier."""
    return to_signed(nib, 4) if signed else nib


def sub_products(x_bits, w_bits, mode, x_signed, w_signed):
    """Return the 16 sub-multiplier outputs, indexed i = 4 * p + q.

    INT8 mode: p is the product (byte) index and q the position class
    (0 = xH*wH, 1 = xH*wL, 2 = xL*wH, 3 = xL*wL). Only the high nibble of a
    signed byte carries the sign; low nibbles are always unsigned.
    INT4 mode: sub-multiplier i multiplies nibble i of x by nibble i of w.
    """
    out = [0] * 16
    for p in range(4):
        for q in range(4):
            i = 4 * p + q
            if mode == MODE_INT8:
                x_hi = q in (0, 1)
                w_hi = q in (0, 2)
                xn = _nibble(x_bits, 2 * p + (1 if x_hi else 0))
                wn = _nibble(w_bits, 2 * p + (1 if w_hi else 0))
                xs = x_signed and x_hi
                ws = w_signed and w_hi
            else:
                xn = _nibble(x_bits, i)
                wn = _nibble(w_bits, i)
                xs = x_signed
                ws = w_signed
            out[i] = _ext5(xn, xs) * _ext5(wn, ws)
    return out


def jack_unit(x_bits, w_bits, mode, x_signed, w_signed, acc_in):
    """One cycle of the unit: acc_in plus the 4 (INT8) or 16 (INT4) products."""
    pp = sub_products(x_bits, w_bits, mode, x_signed, w_signed)
    # 2D sub-word parallelism: same position q across the four products p.
    groups = [pp[q] + pp[4 + q] + pp[8 + q] + pp[12 + q] for q in range(4)]
    if mode == MODE_INT8:
        dot = (groups[0] << 8) + ((groups[1] + groups[2]) << 4) + groups[3]
    else:
        dot = groups[0] + groups[1] + groups[2] + groups[3]
    return to_signed(acc_in + dot, ACC_BITS)


def reference(x_bits, w_bits, mode, x_signed, w_signed, acc_in):
    """Plain integer dot product, used to check the decomposition."""
    count, width = (4, 8) if mode == MODE_INT8 else (16, 4)
    mask = (1 << width) - 1
    total = 0
    for k in range(count):
        xv = (x_bits >> (width * k)) & mask
        wv = (w_bits >> (width * k)) & mask
        if x_signed:
            xv = to_signed(xv, width)
        if w_signed:
            wv = to_signed(wv, width)
        total += xv * wv
    return to_signed(acc_in + total, ACC_BITS)


def pack(values, width):
    """Pack a list of integers into a raw word, `width` bits per element."""
    word = 0
    mask = (1 << width) - 1
    for k, v in enumerate(values):
        word |= (v & mask) << (width * k)
    return word


def gemm_row(x_row, w_cols, mode, x_signed=True, w_signed=True):
    """Dot products of one row of X with several columns of W, chained the way a
    RedMulE row accumulates: each unit adds its products to the incoming
    partial sum. Lengths must be multiples of 4 (INT8) or 16 (INT4)."""
    lanes, width = (4, 8) if mode == MODE_INT8 else (16, 4)
    results = []
    for w_col in w_cols:
        acc = 0
        for start in range(0, len(x_row), lanes):
            xb = pack(x_row[start:start + lanes], width)
            wb = pack(w_col[start:start + lanes], width)
            acc = jack_unit(xb, wb, mode, x_signed, w_signed, acc)
        results.append(acc)
    return results
