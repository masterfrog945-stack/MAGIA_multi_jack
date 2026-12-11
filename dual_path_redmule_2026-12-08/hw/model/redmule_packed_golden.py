"""Golden data for a packed GEMM on RedMulE with the Jack-style unit (FP8, INT8 or INT4).

Z (M x K) = Y (M x K) + X (M x N) * W (N x K), with X and W in one of
* e4m3, e5m2: FP8, two values per 16-bit element, Y and Z FP16;
* int8:       INT8 (or UINT8), two values per element;
* int4:       INT4 (or UINT4), four values per element.
In the integer formats Y is an INT16 bias, the partial sums are INT32, and every result leaves
RedMulE as Z = sat16(floor(acc / 2^shift + 1/2)) (round half up, clamp to INT16).

Packing (what RedMulE sees is an ordinary GEMM on 16-bit elements, reduction length N/L with
L = 2 or 4 values per element; value l of an element sits in bits [b*l+b-1 : b*l], b = 8 or 4):
* X stays row-major: element j of row m holds X[m][L*j .. L*j+L-1], which is how consecutive
  values already sit in memory.
* W is regrouped by software: element (j, k) holds W[L*j .. L*j+L-1][k], so each element
  holds the W values that meet the X values of element j.

Order of the arithmetic (the order of RedMulE's compute-element chain, the same order as
RedMulE's own FP16 golden model):

    acc = Y[m][k]                      (MATMUL: acc = 0; integer formats: Y sign-extended)
    for j in 0 .. N/L-1:
        acc = acc + sum over l of X[m][L*j+l] * W[L*j+l][k]   (FP8: rounded to FP16 per step)
    Z[m][k] = acc                      (integer formats: sat16(floor(acc / 2^shift + 1/2)))

The golden values come from the bit-exact model of the unit (jack_fp8 with the RTL's 42-bit
window; jack_unit_any for the integer modes), i.e. the arithmetic of the hardware.
Independent checks of every output are reported:
* FP8: the exact reference (fp_reference.dot_reference, fractions) per step, and float64 sums
  rounded to FP16 by NumPy (exact for E4M3). Both must agree for E4M3; for E5M2 the 42-bit
  window can drop bits in extreme cases (the window study), so differences are only counted.
* Integers: plain Python integer arithmetic, and the output rounding computed with fractions.
  Both must agree.

Writes RedMulE's test headers (x_input.h, w_input.h, y_input.h, z_output.h, golden.h,
tensor_dim.h) into --inc_dir, in the format of golden-model/FP16/scripts/gemm.py.

usage: python3 redmule_packed_golden.py --m 24 --n 32 --k 16 --fmt e4m3 --inc_dir DIR
       python3 redmule_packed_golden.py --m 24 --n 64 --k 16 --fmt int4 --x_signed 0 --inc_dir DIR
"""

import argparse
import os
import random
import struct
import sys
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fp_reference import dot_reference, fp8_value  # noqa: E402
from jack_fp8_model import (FP_WINDOW, MODE_FP8_E4M3, MODE_FP8_E5M2, jack_fp8,  # noqa: E402
                            jack_unit_any)
from jack_int_model import MODE_INT4, MODE_INT8  # noqa: E402

JACK_FMT = {"e4m3": 0x1, "e5m2": 0x2, "int8": 0x3, "int4": 0x4}   # redmule_pkg::jack_fmt_e
JACK_NAME = {"e4m3": "JackFp8E4M3", "e5m2": "JackFp8E5M2", "int8": "JackInt8", "int4": "JackInt4"}
MODE = {"e4m3": MODE_FP8_E4M3, "e5m2": MODE_FP8_E5M2, "int8": MODE_INT8, "int4": MODE_INT4}
LANES = {"e4m3": 2, "e5m2": 2, "int8": 2, "int4": 4}     # values per 16-bit element
BITS = {"e4m3": 8, "e5m2": 8, "int8": 8, "int4": 4}      # bits per value
NAN16 = 0x7E00

# Worked examples of docs/redmule_integration.md
HAND_X = [[0x3C, 0xB0, 0x44, 0x08]]          # E4M3: 1.5, -0.5, 3, 1/64
HAND_W = [[0x40], [0x34], [0x39], [0xB6]]    # E4M3: 2, 0.75, 1.125, -0.875
HAND_Y = [[0x3C00]]                          # FP16 1.0
HAND_Z = 0x46FC                              # FP16 6.984375
HAND_INT_X = [[100, -50, 7, -128]]           # INT8, signed
HAND_INT_W = [[3], [2], [-4], [5]]           # INT8, signed
HAND_INT_Y = [[10]]                          # INT16 bias
HAND_INT_SHIFT = 2
HAND_INT_Z = -114                            # -458 / 4 = -114.5, rounded half up


# ------------------------------------------------------------------------------------------
# FP8
# ------------------------------------------------------------------------------------------
def fp16_bits(value):
    """Nearest FP16 (ties to even) of a Python float, as a bit pattern."""
    try:
        return int.from_bytes(struct.pack("<e", value), "little")
    except OverflowError:
        return 0xFC00 if value < 0 else 0x7C00


def fp16_float(bits):
    return struct.unpack("<e", bits.to_bytes(2, "little"))[0]


def finite_codes(e5m2):
    """(value, code) for every finite FP8 code, sorted by value."""
    table = []
    for c in range(256):
        v, _ = fp8_value(c, e5m2)
        if not isinstance(v, str):
            table.append((float(v), c))
    table.sort()
    return table


def quantize(x, table):
    """Nearest finite FP8 code (ties to the smaller value; ties do not matter here)."""
    best = min(table, key=lambda vc: abs(vc[0] - x))
    return best[1]


def make_fp8_data(m, n, k, e5m2, data, op, rng):
    table = finite_codes(e5m2)
    if data == "hand":
        if (m, n, k, e5m2, op) != (1, 4, 1, False, "gemm"):
            sys.exit("--data hand with FP8 is the 1 x 4 x 1 E4M3 GEMM of the worked example")
        return HAND_X, HAND_W, HAND_Y
    if data == "normal":
        # network-like: activations ~ N(0, 1), weights ~ N(0, 0.5), bias ~ N(0, 4)
        x = [[quantize(rng.gauss(0, 1.0), table) for _ in range(n)] for _ in range(m)]
        w = [[quantize(rng.gauss(0, 0.5), table) for _ in range(k)] for _ in range(n)]
        y = [[fp16_bits(rng.gauss(0, 4.0)) for _ in range(k)] for _ in range(m)]
    elif data == "wide":
        # finite codes with 2^-10 <= |v| <= 8, equally likely: exponents spread widely, but
        # sums stay far from FP16 overflow, so alignment and rounding are what is tested
        codes = [c for v, c in table if 2.0 ** -10 <= abs(v) <= 8.0]
        x = [[rng.choice(codes) for _ in range(n)] for _ in range(m)]
        w = [[rng.choice(codes) for _ in range(k)] for _ in range(n)]
        y = [[fp16_bits(rng.choice((-1, 1)) * 2.0 ** rng.uniform(-14, 6)) for _ in range(k)]
             for _ in range(m)]
    elif data == "codes":
        # every finite FP8 code equally likely (wide range: overflow to inf, NaN from inf-inf)
        codes = [c for _, c in table]
        x = [[rng.choice(codes) for _ in range(n)] for _ in range(m)]
        w = [[rng.choice(codes) for _ in range(k)] for _ in range(n)]
        y = [[rng.getrandbits(15) % 0x7C00 | (rng.getrandbits(1) << 15) for _ in range(k)]
             for _ in range(m)]
    else:
        raise ValueError(data)
    if op == "matmul":
        y = [[0x0000] * k for _ in range(m)]
    return x, w, y


def numpy_step(xw, ww, e5m2, acc):
    """float64 sum of the two products and acc, rounded to FP16 by NumPy."""
    import numpy as np
    vals = []
    for word in (xw, ww):
        lane = []
        for b in (word & 0xFF, word >> 8):
            v, s = fp8_value(b, e5m2)
            lane.append({"nan": float("nan"), "inf": float("-inf") if s else float("inf")}[v]
                        if isinstance(v, str) else float(v))
        vals.append(lane)
    a = float(np.frombuffer(acc.to_bytes(2, "little"), dtype=np.float16)[0])
    with np.errstate(all="ignore"):
        total = (np.float64(vals[0][0]) * vals[1][0] + np.float64(vals[0][1]) * vals[1][1]) + a
        r = int(np.array(total, dtype=np.float64).astype(np.float16).view(np.uint16))
    if (r & 0x7C00) == 0x7C00 and (r & 0x03FF):
        r = NAN16                                  # any NaN counts as the canonical one
    return r


def golden_fp8(xp, wp, y, m, n, k, mode, checks):
    e5m2 = mode == MODE_FP8_E5M2
    z = [[0] * k for _ in range(m)]
    diff_exact = diff_numpy = 0
    for i in range(m):
        for c in range(k):
            acc = acc_e = acc_n = y[i][c]
            for j in range(n // 2):
                acc = jack_fp8(xp[i][j], wp[j][c], mode, acc, FP_WINDOW)
                if checks:
                    acc_e = dot_reference(xp[i][j], wp[j][c], e5m2, acc_e)
                    acc_n = numpy_step(xp[i][j], wp[j][c], e5m2, acc_n)
            z[i][c] = acc
            if checks:
                diff_exact += acc != acc_e
                diff_numpy += acc != acc_n
    return z, diff_exact, diff_numpy


# ------------------------------------------------------------------------------------------
# Integers
# ------------------------------------------------------------------------------------------
def int_range(bits, signed):
    return (-(1 << (bits - 1)), (1 << (bits - 1)) - 1) if signed else (0, (1 << bits) - 1)


def make_int_data(m, n, k, bits, xs, ws, data, op, rng):
    if data == "hand":
        if (m, n, k, bits, xs, ws, op) != (1, 4, 1, 8, 1, 1, "gemm"):
            sys.exit("--data hand with integers is the 1 x 4 x 1 signed INT8 GEMM of the example")
        return HAND_INT_X, HAND_INT_W, HAND_INT_Y

    def value(signed):
        lo, hi = int_range(bits, signed)
        if data == "codes":                       # every value equally likely
            return rng.randint(lo, hi)
        if data == "normal":                      # network-like: most values small
            v = rng.gauss(0, (hi - lo) / 6)
            v = abs(v) if not signed else v
            return max(lo, min(hi, round(v)))
        sys.exit(f"--data {data} is not defined for integer formats (normal, codes, hand)")

    x = [[value(xs) for _ in range(n)] for _ in range(m)]
    w = [[value(ws) for _ in range(k)] for _ in range(n)]
    if data == "codes":
        y = [[rng.randint(-32768, 32767) for _ in range(k)] for _ in range(m)]
    else:
        y = [[max(-32768, min(32767, round(rng.gauss(0, 2000)))) for _ in range(k)]
             for _ in range(m)]
    if op == "matmul":
        y = [[0] * k for _ in range(m)]
    return x, w, y


def to_s32(v):
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v >> 31 else v


def requant(acc, shift):
    """What the engine's output stage does: round half up, arithmetic shift, saturate."""
    r = (acc + (1 << (shift - 1) if shift else 0)) >> shift
    return max(-32768, min(32767, r)), not -32768 <= r <= 32767


def requant_reference(acc, shift):
    """The same, written from the definition with fractions."""
    r = Fraction(acc, 1 << shift) + Fraction(1, 2)
    r = r.numerator // r.denominator                 # floor
    return max(-32768, min(32767, r))


def golden_int(x, w, xp, wp, y, m, n, k, mode, lanes, xs, ws, checks):
    """INT32 partial sums of every output, from the unit's model (and plain integers)."""
    acc = [[0] * k for _ in range(m)]
    diff = 0
    for i in range(m):
        for c in range(k):
            a = y[i][c]                                  # INT16 bias, sign-extended
            for j in range(n // lanes):
                a = to_s32(jack_unit_any(xp[i][j], wp[j][c], mode, bool(xs), bool(ws),
                                         a & 0xFFFFFFFF))
            acc[i][c] = a
            if checks:
                plain = to_s32(y[i][c] + sum(x[i][t] * w[t][c] for t in range(n)))
                diff += a != plain
    return acc, diff


# ------------------------------------------------------------------------------------------
# Packing and headers
# ------------------------------------------------------------------------------------------
def pack(x, w, m, n, k, lanes, bits):
    mask = (1 << bits) - 1

    def element(vals):
        return sum((v & mask) << (bits * l) for l, v in enumerate(vals))

    xp = [[element(x[i][lanes * j:lanes * j + lanes]) for j in range(n // lanes)]
          for i in range(m)]
    wp = [[element([w[lanes * j + l][c] for l in range(lanes)]) for c in range(k)]
          for j in range(n // lanes)]
    return xp, wp


def write_array(path, ctype, name, rows):
    flat = [v for row in rows for v in row]
    width = 4 if ctype == "uint16_t" else 8
    with open(path, "w") as f:
        f.write(" /* Header file generated by redmule_packed_golden.py (thesis extension) */\n")
        f.write(f"{ctype} {name} [{len(flat)}] = {{\n")
        for r, row in enumerate(rows):
            last_row = r == len(rows) - 1
            f.write(", ".join(f"0x{v:0{width}x}" for v in row))
            f.write(" \n" if last_row else ",\n")
        f.write("};")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--m", type=int, required=True, help="rows of X and Z")
    ap.add_argument("--n", type=int, required=True,
                    help="values along the reduction (a multiple of 2, or of 4 for int4)")
    ap.add_argument("--k", type=int, required=True, help="columns of W and Z")
    ap.add_argument("--fmt", choices=list(JACK_FMT), default="e4m3")
    ap.add_argument("--op", choices=["gemm", "matmul"], default="gemm")
    ap.add_argument("--data", choices=["normal", "wide", "codes", "hand"], default="normal")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--x_signed", type=int, choices=[0, 1], default=1, help="integer formats")
    ap.add_argument("--w_signed", type=int, choices=[0, 1], default=1, help="integer formats")
    ap.add_argument("--shift", default="auto",
                    help="integer formats: output shift 0..31, or auto (smallest without clamping)")
    ap.add_argument("--no_checks", action="store_true", help="skip the independent checks")
    ap.add_argument("--force_jack_fmt", type=int, default=None,
                    help="negative control: program this jack_fmt code instead (test must fail)")
    ap.add_argument("--force_x_signed", type=int, choices=[0, 1], default=None,
                    help="negative control: program this X signedness instead (test must fail)")
    ap.add_argument("--inc_dir", required=True)
    a = ap.parse_args()
    lanes, bits, mode = LANES[a.fmt], BITS[a.fmt], MODE[a.fmt]
    is_int = a.fmt.startswith("int")
    if a.n % lanes:
        sys.exit(f"N must be a multiple of {lanes}: {lanes} {a.fmt} values per 16-bit element")

    rng = random.Random(a.seed)
    shift = 0
    if is_int:
        x, w, y = make_int_data(a.m, a.n, a.k, bits, a.x_signed, a.w_signed, a.data, a.op, rng)
        xp, wp = pack(x, w, a.m, a.n, a.k, lanes, bits)
        acc, d_plain = golden_int(x, w, xp, wp, y, a.m, a.n, a.k, mode, lanes, a.x_signed,
                                  a.w_signed, not a.no_checks)
        flat_acc = [v for row in acc for v in row]
        if a.data == "hand":
            shift = HAND_INT_SHIFT
        elif a.shift == "auto":
            shift = next(s for s in range(32) if not any(requant(v, s)[1] for v in flat_acc))
        else:
            shift = int(a.shift)
        zi = [[requant(v, shift)[0] for v in row] for row in acc]
        z = [[v & 0xFFFF for v in row] for row in zi]
        y_bits = [[v & 0xFFFF for v in row] for row in y]
        d_round = 0 if a.no_checks else sum(requant(v, shift)[0] != requant_reference(v, shift)
                                            for v in flat_acc)
        if a.data == "hand":
            assert zi[0][0] == HAND_INT_Z, zi[0][0]
            print(f"hand example: X elements {[hex(v) for v in xp[0]]}, W elements "
                  f"{[hex(r[0]) for r in wp]}, Y {y[0][0]}, partial sum {acc[0][0]}, "
                  f"shift {shift} -> Z {zi[0][0]} (0x{z[0][0]:04x})")
    else:
        x, w, y_bits = make_fp8_data(a.m, a.n, a.k, a.fmt == "e5m2", a.data, a.op, rng)
        xp, wp = pack(x, w, a.m, a.n, a.k, lanes, bits)
        z, d_exact, d_numpy = golden_fp8(xp, wp, y_bits, a.m, a.n, a.k, mode, not a.no_checks)
        if a.data == "hand":
            assert z[0][0] == HAND_Z, hex(z[0][0])
            print(f"hand example: X words {[hex(v) for v in xp[0]]}, W words "
                  f"{[hex(r[0]) for r in wp]}, Y 0x{y_bits[0][0]:04x} -> Z 0x{z[0][0]:04x}")

    os.makedirs(a.inc_dir, exist_ok=True)
    for f in os.listdir(a.inc_dir):
        os.remove(os.path.join(a.inc_dir, f))
    write_array(f"{a.inc_dir}/x_input.h", "uint16_t", "x_inp", xp)
    write_array(f"{a.inc_dir}/w_input.h", "uint16_t", "w_inp", wp)
    write_array(f"{a.inc_dir}/y_input.h", "uint16_t", "y_inp", y_bits)
    write_array(f"{a.inc_dir}/z_output.h", "uint16_t", "z_oup", z)
    flat = [v for row in z for v in row] + [0]
    pairs = [[flat[i] | (flat[i + 1] << 16)] for i in range(0, a.m * a.k, 2)]
    write_array(f"{a.inc_dir}/golden.h", "uint32_t", "golden", pairs)
    code = JACK_FMT[a.fmt] if a.force_jack_fmt is None else a.force_jack_fmt
    xs_prog = a.x_signed if a.force_x_signed is None else a.force_x_signed
    with open(f"{a.inc_dir}/tensor_dim.h", "w") as f:
        f.write(" /* Header file generated by redmule_packed_golden.py (thesis extension) */\n")
        f.write("#ifndef __TENSOR_DIM__\n#define __TENSOR_DIM__\n\n")
        f.write(f"#define M_SIZE  {a.m} \n")
        f.write(f"#define N_SIZE  {a.n // lanes} /* 16-bit elements: {a.n} {a.fmt} values, "
                f"{lanes} per element */\n")
        f.write(f"#define K_SIZE  {a.k}\n")
        f.write("#define SRC_FMT FP16 /* the streamer moves 16-bit elements, no cast */\n")
        f.write("#define DST_FMT FP16\n#define FPFORMAT 16\n")
        note = (f"NEGATIVE CONTROL: data are {a.fmt}" if a.force_jack_fmt is not None
                else JACK_NAME[a.fmt])
        f.write(f"#define JACK_FMT 0x{code:x} /* {note} */\n")
        if is_int:
            note = " /* NEGATIVE CONTROL */" if a.force_x_signed is not None else ""
            f.write(f"#define JACK_X_SIGNED {xs_prog}{note}\n")
            f.write(f"#define JACK_W_SIGNED {a.w_signed}\n")
            f.write(f"#define JACK_SHIFT {shift}\n")
        f.write(f"uint8_t gemm_ops = {'GEMM' if a.op == 'gemm' else 'MATMUL'}; \n\n#endif\n")

    print(f"packed {a.fmt.upper()} {a.op}: M={a.m} N={a.n} values ({a.n // lanes} elements) "
          f"K={a.k}, data={a.data}, seed={a.seed}")
    if is_int:
        big = max((abs(v) for v in flat_acc), default=0)
        sat = sum(requant(v, shift)[1] for v in flat_acc)
        print(f"x {'signed' if a.x_signed else 'unsigned'}, w "
              f"{'signed' if a.w_signed else 'unsigned'}; largest |partial sum| {big} "
              f"({big.bit_length() + 1} bits with sign); shift {shift}; "
              f"{sat} of {len(flat_acc)} outputs clamped")
        if not a.no_checks:
            print(f"golden vs plain integer arithmetic:        {d_plain} outputs differ")
            print(f"golden vs output rounding from fractions:  {d_round} outputs differ")
            if d_plain or d_round:
                sys.exit("integer golden disagrees with the independent reference")
    else:
        vals = [fp16_float(v) for row in z for v in row]
        finite = [v for v in vals if v == v and abs(v) != float("inf")]
        print(f"outputs: {len(vals)}, finite {len(finite)}, "
              f"range [{min(finite, default=0):.4g}, {max(finite, default=0):.4g}]")
        if not a.no_checks:
            print(f"golden vs exact reference, per-step chain: {d_exact} outputs differ")
            print(f"golden vs float64 + NumPy FP16 rounding:   {d_numpy} outputs differ")
            if a.fmt == "e4m3" and (d_exact or d_numpy):
                sys.exit("E4M3 golden disagrees with an exact reference")
    print(f"headers written to {a.inc_dir}")


if __name__ == "__main__":
    main()
