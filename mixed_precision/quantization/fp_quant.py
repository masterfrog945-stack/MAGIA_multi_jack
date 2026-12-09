"""Low-precision floating point (FP16 / FP8) simulation.

A float format is (sign, E exponent bits, M mantissa bits, bias). Rounding a
real number to it is done exactly in FP32: find the binade 2^e of |x| (never
below the smallest normal exponent, so subnormals come out naturally), round
|x| / 2^(e-M) to the nearest integer (ties to even) and scale back.

Formats
-------
FP16        S1 E5 M10, bias 15, max 65504                  (current MAGIA baseline)
FP8_E4M3    S1 E4 M3,  bias 7,  max 240, has Inf/NaN        IEEE-style. This is the
            encoding decoded by GVSoC LightRedmule v2 (fp8e4m3_to_float) and FPnew FP8ALT.
FP8_E4M3FN  S1 E4 M3,  bias 7,  max 448, no Inf             OCP / NVIDIA variant
FP8_E5M2    S1 E5 M2,  bias 15, max 57344, has Inf/NaN

`gvsoc_fp8_e4m3()` reproduces bit-for-bit what LightRedmule v2 does when it
converts an FP32 FMA result back to FP8 (float_to_fp8e4m3 in
gvsoc/pulp/pulp/light_redmule/light_redmule_v2.cpp). That routine rounds half
away from zero, does not carry a mantissa overflow into the exponent, and
returns Inf for |x| >= 256. See README.md, section "FP8 on the current GVSoC".

    python quantization/fp_quant.py      # worked example + self-tests
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class FloatFormat:
    name: str
    exp_bits: int
    man_bits: int
    bias: int
    max_value: float
    has_inf: bool

    @property
    def bits(self) -> int:
        return 1 + self.exp_bits + self.man_bits

    @property
    def min_exp(self) -> int:          # exponent of the smallest normal number
        return 1 - self.bias

    @property
    def min_normal(self) -> float:
        return 2.0 ** self.min_exp

    @property
    def min_subnormal(self) -> float:
        return 2.0 ** (self.min_exp - self.man_bits)


FP16 = FloatFormat("FP16", 5, 10, 15, 65504.0, True)
FP8_E4M3 = FloatFormat("FP8_E4M3", 4, 3, 7, 240.0, True)
FP8_E4M3FN = FloatFormat("FP8_E4M3FN", 4, 3, 7, 448.0, False)
FP8_E5M2 = FloatFormat("FP8_E5M2", 5, 2, 15, 57344.0, True)
FORMATS = {f.name: f for f in (FP16, FP8_E4M3, FP8_E4M3FN, FP8_E5M2)}
FORMATS["FP8"] = FP8_E4M3


def quantize_float(x: torch.Tensor, fmt: FloatFormat, saturate: bool = True) -> torch.Tensor:
    """Round to the nearest value of `fmt` (ties to even). Overflow saturates to
    +-max_value, or becomes +-Inf when saturate=False and the format has Inf."""
    x = torch.as_tensor(x).float()
    a = x.abs()
    _, e = torch.frexp(a)                                  # a = m * 2^e, m in [0.5, 1)
    exp = torch.clamp(e - 1, min=fmt.min_exp)              # binade, subnormals share min_exp
    step = torch.ldexp(torch.ones_like(a), exp - fmt.man_bits)
    q = torch.round(a / step) * step
    over = q > fmt.max_value
    if saturate or not fmt.has_inf:
        q = torch.where(over, torch.full_like(q, fmt.max_value), q)
    else:
        q = torch.where(over, torch.full_like(q, float("inf")), q)
    q = torch.where(torch.isfinite(a), q, a)               # keep Inf / NaN inputs
    return torch.copysign(q, x)


def pow2_scale(amax: float, fmt: FloatFormat) -> float:
    """Largest 2^k with amax * 2^k <= max_value. Multiplying by 2^k is exact, so
    it only moves the tensor away from overflow / underflow; the scale can be
    folded into the following BN or bias step."""
    if amax <= 0:
        return 1.0
    return float(2.0 ** np.floor(np.log2(fmt.max_value / amax)))


def fake_quantize_fp(x: torch.Tensor, fmt: FloatFormat, scaling: str = "none",
                     amax: float | None = None) -> torch.Tensor:
    """scaling='none': direct cast (what the hardware does with no extra software).
    scaling='pow2': per-tensor power-of-two pre-scale chosen from `amax`."""
    if scaling == "none":
        return quantize_float(x, fmt)
    if scaling == "pow2":
        s = pow2_scale(float(x.abs().max()) if amax is None else amax, fmt)
        return quantize_float(x * s, fmt) / s
    raise ValueError(f"Unknown FP scaling {scaling}")


# ----------------------------------------------------------------- bit encodings
def encode_fp8(x, fmt: FloatFormat) -> np.ndarray:
    """Values already on the fmt grid -> uint8 codes (S | E | M)."""
    if fmt.bits != 8:
        raise ValueError("encode_fp8 needs an 8-bit format")
    x = torch.as_tensor(x).float()
    q = quantize_float(x, fmt)
    a = q.abs()
    _, e = torch.frexp(a)
    exp = torch.clamp(e - 1, min=fmt.min_exp)
    sub = a < fmt.min_normal
    field_e = torch.where(sub, torch.zeros_like(exp), exp + fmt.bias)
    frac = torch.where(sub, a / fmt.min_subnormal,
                       (a / torch.ldexp(torch.ones_like(a), exp) - 1) * 2 ** fmt.man_bits)
    code = (torch.signbit(q).int() << 7) | (field_e.int() << fmt.man_bits) | torch.round(frac).int()
    return code.numpy().astype(np.uint8)


def decode_fp8(codes, fmt: FloatFormat) -> np.ndarray:
    c = np.asarray(codes, np.uint8).astype(np.int64)
    s = np.where(c >> 7, -1.0, 1.0)
    e = (c >> fmt.man_bits) & ((1 << fmt.exp_bits) - 1)
    m = c & ((1 << fmt.man_bits) - 1)
    emax_field = (1 << fmt.exp_bits) - 1
    val = np.where(e == 0, m * fmt.min_subnormal,
                   (1 + m / 2 ** fmt.man_bits) * np.exp2(e - fmt.bias))
    if fmt.has_inf:
        val = np.where(e == emax_field, np.where(m == 0, np.inf, np.nan), val)
    else:  # OCP E4M3FN: only S.1111.111 is NaN
        val = np.where((e == emax_field) & (m == (1 << fmt.man_bits) - 1), np.nan, val)
    return (s * val).astype(np.float32)


# ----------------------------------------------------------------- GVSoC model
def _round_half_away(t: torch.Tensor) -> torch.Tensor:   # C roundf() for t >= 0
    return torch.floor(t + 0.5)


def gvsoc_fp8_e4m3(x: torch.Tensor) -> torch.Tensor:
    """float -> FP8 -> float exactly as LightRedmule v2's float_to_fp8e4m3 +
    fp8e4m3_to_float. Used for the FMA result in its FP8 GEMM mode."""
    x = torch.as_tensor(x).float()
    a = x.abs()
    m, e = torch.frexp(a)
    eb = e + 6                                            # exponent += FP8_BIAS - 1
    sub_frac = _round_half_away(a * 512.0).int() & 7      # roundf(v / 2^-6 * 8) & 0x07
    sub_val = sub_frac.float() / 8.0 * 2.0 ** -6
    nrm_frac = _round_half_away((m - 0.5) * 16.0).int() & 7   # no carry into the exponent
    nrm_val = (1.0 + nrm_frac.float() / 8.0) * torch.ldexp(torch.ones_like(a), eb - 7)
    out = torch.where(eb < 1, sub_val, torch.where(eb > 14, torch.full_like(a, float("inf")), nrm_val))
    out = torch.where(a == 0, torch.zeros_like(a), out)
    out = torch.where(torch.isnan(a), a, out)
    return torch.where(x < 0, -out, out)


# ----------------------------------------------------------------- demo / tests
def _demo():
    w = torch.tensor([-0.82, -0.35, 0.12, 0.68])
    print(f"  {'original':>9}" + "".join(f" {f:>11}" for f in ("FP16", "FP8_E4M3", "FP8_E5M2")))
    rows = {f: quantize_float(w, FORMATS[f]) for f in ("FP16", "FP8_E4M3", "FP8_E5M2")}
    for i, v in enumerate(w.tolist()):
        print(f"  {v:9.4f}" + "".join(f" {rows[f][i].item():11.6f}" for f in rows))
    print("  max abs error" + "".join(f" {(rows[f] - w).abs().max().item():9.6f}" for f in rows))
    probe = torch.tensor([0.12, 1.95, 3.9, 100.0, 236.0, 250.0, 300.0])
    print("\nGVSoC FP8 accumulator conversion vs correct E4M3 (round-to-nearest-even):")
    print(f"  {'value':>8} {'correct':>9} {'GVSoC':>9}")
    for v, c, g in zip(probe.tolist(), quantize_float(probe, FP8_E4M3, saturate=False).tolist(),
                       gvsoc_fp8_e4m3(probe).tolist()):
        print(f"  {v:8.3f} {c:9.4f} {g:9.4f}")


def _self_test():
    g = torch.Generator().manual_seed(0)
    mag = torch.exp2(torch.empty(200_000).uniform_(-30, 20, generator=g))
    x = mag * torch.where(torch.rand(200_000, generator=g) < 0.5, -1.0, 1.0)
    # FP16 against torch's IEEE half conversion, including subnormals and overflow
    assert torch.equal(quantize_float(x, FP16, saturate=False), x.half().float())
    # FP8 against torch's float8 dtypes inside each format's finite range
    for fmt, dtype in ((FP8_E5M2, torch.float8_e5m2), (FP8_E4M3FN, torch.float8_e4m3fn),
                       (FP8_E4M3, torch.float8_e4m3fn)):
        xs = x[x.abs() <= fmt.max_value]
        assert torch.equal(quantize_float(xs, fmt), xs.to(dtype).float()), fmt.name
    # encode / decode every finite FP8 code
    for fmt in (FP8_E4M3, FP8_E4M3FN, FP8_E5M2):
        codes = np.arange(256, dtype=np.uint8)
        vals = decode_fp8(codes, fmt)
        ok = np.isfinite(vals)
        assert np.array_equal(encode_fp8(vals[ok], fmt), codes[ok]), fmt.name
        assert np.nanmax(vals[ok]) == fmt.max_value, fmt.name
    # the GVSoC routine is exact on grid points it can represent ...
    grid = torch.from_numpy(decode_fp8(np.arange(256, dtype=np.uint8), FP8_E4M3))
    finite = torch.isfinite(grid) & (grid.abs() > 0)
    assert torch.equal(gvsoc_fp8_e4m3(grid[finite]), grid[finite])
    # ... but drops the carry: 1.95 -> 1.0 instead of 2.0, 250 -> 128, 300 -> Inf
    assert gvsoc_fp8_e4m3(torch.tensor([1.95, 250.0, 300.0])).tolist() == [1.0, 128.0, float("inf")]
    print("\nfp_quant self-tests passed")


if __name__ == "__main__":
    _demo()
    _self_test()
