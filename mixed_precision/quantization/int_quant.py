"""Uniform integer quantization (INT8 / INT4 / any width) with fake-quant helpers.

Conventions used throughout this project
----------------------------------------
* Weights: symmetric, narrow range. INT8 -> [-127, 127], INT4 -> [-7, 7].
      Q_max = 2^(b-1) - 1,  s = max|W| / Q_max,  W_q = clip(round(W/s), -Q_max, Q_max)
  `axis=None` uses one scale for the whole tensor (the formula above);
  `axis=0` uses one scale per output channel (default for the experiments).
* Activations feeding a MAC are non-negative in ResNet-8 (image pixels, ReLU
  and average-pool outputs), so they use the unsigned range [0, 2^b - 1] with
  one scale per tensor. A signed tensor falls back to the symmetric range.
* round() is round-half-to-even (numpy and torch default).

Fake quantization = quantize then dequantize, so the network still runs in
floating point but every value sits on the integer grid. It measures accuracy,
not speed, and it does not model integer accumulator overflow or requantization.

    python quantization/int_quant.py     # worked example + self-tests
"""
from __future__ import annotations

import numpy as np
import torch


def int_range(bits: int, signed: bool = True, narrow: bool = True) -> tuple[int, int]:
    if bits < 2:
        raise ValueError("Use at least 2 bits")
    if signed:
        qmax = 2 ** (bits - 1) - 1
        return (-qmax if narrow else -qmax - 1), qmax
    return 0, 2 ** bits - 1


def _as_tensor(x) -> torch.Tensor:
    return x if isinstance(x, torch.Tensor) else torch.as_tensor(np.asarray(x, np.float32))


def compute_scale(x, bits: int, signed: bool = True, axis: int | None = None,
                  clip: float | torch.Tensor | None = None) -> torch.Tensor:
    """Scale s so that `clip` (default: max |x|, per tensor or per `axis`) maps to Q_max."""
    x = _as_tensor(x).float()
    if clip is None:
        if axis is None:
            clip = x.abs().max()
        else:
            dims = [d for d in range(x.dim()) if d != axis]
            clip = x.abs().amax(dim=dims, keepdim=True)
    clip = torch.as_tensor(clip, dtype=torch.float32)
    qmax = int_range(bits, signed)[1]
    return torch.where(clip > 0, clip / qmax, torch.ones_like(clip))


def quantize(x, scale, bits: int, signed: bool = True) -> torch.Tensor:
    """Real values -> integer codes (returned as int32)."""
    qmin, qmax = int_range(bits, signed)
    return torch.clamp(torch.round(_as_tensor(x).float() / scale), qmin, qmax).to(torch.int32)


def dequantize(q, scale) -> torch.Tensor:
    return _as_tensor(q).float() * scale


def fake_quantize(x, bits: int, signed: bool = True, axis: int | None = None, clip=None) -> torch.Tensor:
    scale = compute_scale(x, bits, signed, axis, clip)
    return dequantize(quantize(x, scale, bits, signed), scale)


# ----------------------------------------------------------------- NumPy API from the plan
def quantize_symmetric(x, bits: int = 8):
    """Per-tensor symmetric quantization, NumPy in / NumPy out: returns (q, scale).

    q is stored as int8 even for INT4/INT2; only the value range is narrower.
    Real INT4 deployment packs two codes per byte (see pack_int4)."""
    x = np.asarray(x, dtype=np.float32)
    qmax = 2 ** (bits - 1) - 1
    max_abs = float(np.max(np.abs(x)))
    scale = max_abs / qmax if max_abs > 0 else 1.0
    q = np.clip(np.round(x / scale), -qmax, qmax)
    return q.astype(np.int8), scale


def dequantize_np(q, scale):
    return q.astype(np.float32) * scale


# ----------------------------------------------------------------- calibration
def search_clip(samples: torch.Tensor, bits: int, signed: bool, amax: float,
                method: str = "mse", grid: int = 91) -> float:
    """Choose the clipping value for a per-tensor activation quantizer.

    max        : clip = observed max |x| over the calibration set
    mse        : clip in [0.1, 1.0] * amax minimising the fake-quant MSE on `samples`
    percentile : 99.99th percentile of |x|
    """
    if amax <= 0:
        return 1.0
    if method == "max":
        return float(amax)
    if method == "percentile":
        return float(torch.quantile(samples.abs().float()[:2_000_000], 0.9999))
    if method != "mse":
        raise ValueError(f"Unknown calibration method {method}")
    best, best_err = amax, float("inf")
    for ratio in torch.linspace(0.1, 1.0, grid):
        clip = float(amax * ratio)
        err = torch.mean((fake_quantize(samples, bits, signed, clip=clip) - samples) ** 2).item()
        if err < best_err:
            best, best_err = clip, err
    return float(best)


def search_weight_clip(w: torch.Tensor, bits: int, grid: int = 51) -> torch.Tensor:
    """Per-output-channel clip in [0.5, 1.0] * max|w| minimising weight MSE.
    Returns a (Cout, 1, ...) tensor that broadcasts against w."""
    flat = w.reshape(w.shape[0], -1).float()
    amax = flat.abs().amax(dim=1, keepdim=True)
    best_clip, best_err = amax.clone(), torch.full_like(amax, float("inf"))
    for ratio in torch.linspace(0.5, 1.0, grid):
        clip = amax * ratio
        err = ((fake_quantize(flat, bits, clip=clip) - flat) ** 2).mean(dim=1, keepdim=True)
        better = err < best_err
        best_err, best_clip = torch.where(better, err, best_err), torch.where(better, clip, best_clip)
    return best_clip.reshape(w.shape[0], *([1] * (w.dim() - 1)))


# ----------------------------------------------------------------- INT4 packing
def pack_int4(q) -> np.ndarray:
    """Two signed 4-bit codes per byte: even element in the low nibble."""
    q = np.asarray(q).reshape(-1)
    if q.min() < -8 or q.max() > 7:
        raise ValueError("INT4 codes must be in [-8, 7]")
    if q.size % 2:
        q = np.pad(q, (0, 1))
    u = q.astype(np.int8).view(np.uint8) & 0xF
    return (u[0::2] | (u[1::2] << 4)).astype(np.uint8)


def unpack_int4(packed, count: int) -> np.ndarray:
    packed = np.asarray(packed, np.uint8)
    nib = np.empty(packed.size * 2, np.int8)
    nib[0::2], nib[1::2] = packed & 0xF, packed >> 4
    return np.where(nib >= 8, nib - 16, nib).astype(np.int8)[:count]


# ----------------------------------------------------------------- demo / tests
def _demo():
    w = np.array([-0.82, -0.35, 0.12, 0.68])
    for bits in (2, 4, 8):
        q, s = quantize_symmetric(w, bits)
        r = dequantize_np(q, s)
        qmax = 2 ** (bits - 1) - 1
        print(f"\nINT{bits}: range [{-qmax}, {qmax}], scale {s:.6f}")
        print(f"  {'original':>9} {'int code':>9} {'dequant':>9} {'abs error':>10}")
        for a, b, c in zip(w, q, r):
            print(f"  {a:9.4f} {int(b):9d} {c:9.4f} {abs(a - c):10.4f}")


def _self_test():
    q, s = quantize_symmetric([-0.82, -0.35, 0.12, 0.68], 4)
    assert q.tolist() == [-7, -3, 1, 6] and abs(s - 0.82 / 7) < 1e-7
    # torch path agrees with the NumPy path (per tensor)
    w = np.random.default_rng(0).normal(size=(16, 3, 3, 3)).astype(np.float32)
    for bits in (4, 8):
        qn, sn = quantize_symmetric(w, bits)
        assert np.allclose(fake_quantize(w, bits).numpy(), qn * np.float32(sn), atol=1e-6)
    # per-channel: every output channel uses its full range
    q8 = quantize(w, compute_scale(w, 8, axis=0), 8)
    assert (q8.abs().amax(dim=(1, 2, 3)) == 127).all()
    # unsigned activation range
    x = torch.linspace(0, 10, 101)
    assert fake_quantize(x, 4, signed=False).unique().numel() == 16
    # INT4 packing round trip
    codes = np.arange(-8, 8)
    assert np.array_equal(unpack_int4(pack_int4(codes), codes.size), codes)
    print("\nint_quant self-tests passed")


if __name__ == "__main__":
    _demo()
    _self_test()
