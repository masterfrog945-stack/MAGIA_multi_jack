"""Per-layer precision policies: read a policy JSON and attach quantizers.

Policy file (configs/precision_policy.json)
-------------------------------------------
    {
      "conv_0": {"weight": "FP16", "activation": "FP16"},
      "conv_1": {"weight": "FP8",  "activation": "FP8"},
      "conv_3": "INT8",                              # shorthand: same for W and A
      "conv_4": {"weight": "INT4", "activation": "INT8", "accumulation": "fp16"}
    }

Layer names: conv_0 ... conv_8 in ONNX order and fc (the final Gemm); see
results/layer_info.csv for the mapping to ONNX node numbers. Layers that are
not listed stay FP16. Keys starting with "_" are ignored (comments).

Precisions: FP32 (no rounding), FP16, FP8 (= FP8_E4M3), FP8_E4M3, FP8_E4M3FN,
FP8_E5M2, INT8, INT4, or any INTn with 2 <= n <= 16.

Optional per-layer keys override the global QuantConfig:
    weight_granularity  channel | tensor     (INT weights)
    weight_clip         max | mse            (INT weights)
    act_calibration     mse | max | percentile (INT activations)
    fp8_scaling         none | pow2          (FP8 weights and activations)
    accumulation        fp32 | fp16 | fp8_e4m3 | fp8_e4m3_gvsoc
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace, asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from quantization.fp_quant import FORMATS, FP16, FP8_E4M3, FloatFormat, fake_quantize_fp, \
    gvsoc_fp8_e4m3, quantize_float
from quantization.int_quant import compute_scale, fake_quantize, search_clip, search_weight_clip


# ----------------------------------------------------------------- precision names
@dataclass(frozen=True)
class Precision:
    name: str
    kind: str                    # "none" | "float" | "int"
    bits: int
    fmt: FloatFormat | None = None


def parse_precision(name: str) -> Precision:
    key = str(name).strip().upper()
    if key == "FP32":
        return Precision("FP32", "none", 32)
    if key in FORMATS:
        fmt = FORMATS[key]
        return Precision(fmt.name, "float", fmt.bits, fmt)
    m = re.fullmatch(r"INT(\d+)", key)
    if m and 2 <= int(m.group(1)) <= 16:
        return Precision(key, "int", int(m.group(1)))
    raise ValueError(f"Unknown precision '{name}'")


@dataclass(frozen=True)
class QuantConfig:
    weight_granularity: str = "channel"
    weight_clip: str = "max"
    act_calibration: str = "mse"
    fp8_scaling: str = "none"
    accumulation: str = "fp32"


ACCUMULATIONS = ("fp32", "fp16", "fp8_e4m3", "fp8_e4m3_gvsoc")
_ROUND = {
    "fp16": lambda t: t.half().float(),
    "fp8_e4m3": lambda t: quantize_float(t, FP8_E4M3, saturate=True),
    "fp8_e4m3_gvsoc": gvsoc_fp8_e4m3,
}


# ----------------------------------------------------------------- calibration
class Calibration:
    """Activation statistics of every MAC input, collected once on the FP16 model
    with training images. Clipping values are searched lazily and cached."""

    def __init__(self, model, images, per_image: int = 2048, batch: int = 250, seed: int = 0):
        self.stats, self._clips = {}, {}
        gen = torch.Generator().manual_seed(seed)
        saved = {n: m.quant for n, m in model.mac_layers.items()}
        hooks, samples = [], {n: [] for n in model.mac_layers}
        amax = {n: 0.0 for n in model.mac_layers}
        amin = {n: float("inf") for n in model.mac_layers}

        def hook(name):
            def fn(_module, args):
                x = args[0].detach().reshape(args[0].shape[0], -1)
                amax[name] = max(amax[name], x.abs().max().item())
                amin[name] = min(amin[name], x.min().item())
                k = min(per_image, x.shape[1])
                idx = torch.rand(x.shape, generator=gen).argsort(dim=1)[:, :k]
                samples[name].append(torch.gather(x, 1, idx).reshape(-1))
            return fn

        for n, m in model.mac_layers.items():
            m.quant = None
            hooks.append(m.register_forward_pre_hook(hook(n)))
        with torch.no_grad():
            for i in range(0, len(images), batch):
                model(torch.as_tensor(images[i:i + batch]).float())
        for h in hooks:
            h.remove()
        for n, m in model.mac_layers.items():
            m.quant = saved[n]
            self.stats[n] = {"amax": amax[n], "min": amin[n], "samples": torch.cat(samples[n])}
        self.images = len(images)

    def signed(self, layer: str) -> bool:
        return self.stats[layer]["min"] < 0

    def act_clip(self, layer: str, bits: int, method: str) -> float:
        key = (layer, bits, method)
        if key not in self._clips:
            s = self.stats[layer]
            self._clips[key] = search_clip(s["samples"], bits, self.signed(layer), s["amax"], method)
        return self._clips[key]


# ----------------------------------------------------------------- per-layer quantizer
class LayerQuant:
    def __init__(self, name: str, weight: Precision, act: Precision, cfg: QuantConfig, calib: Calibration):
        if cfg.accumulation not in ACCUMULATIONS:
            raise ValueError(f"accumulation must be one of {ACCUMULATIONS}")
        self.name, self.w, self.a, self.cfg, self.calib = name, weight, act, cfg, calib
        self._wq = None
        self.act_clip = None
        if act.kind == "int":
            self.act_clip = calib.act_clip(name, act.bits, cfg.act_calibration)

    def describe(self) -> dict:
        return {"layer": self.name, "weight": self.w.name, "activation": self.a.name,
                "act_clip": self.act_clip, **asdict(self.cfg)}

    # weights are static: quantize once
    def weight(self, w: torch.Tensor) -> torch.Tensor:
        if self._wq is None:
            w = w.detach()
            if self.w.kind == "int":
                if self.cfg.weight_granularity == "tensor":
                    clip = None if self.cfg.weight_clip == "max" else \
                        search_weight_clip(w.reshape(1, -1), self.w.bits).reshape(())
                    self._wq = fake_quantize(w, self.w.bits, clip=clip)
                else:
                    clip = search_weight_clip(w, self.w.bits) if self.cfg.weight_clip == "mse" else None
                    self._wq = fake_quantize(w, self.w.bits, axis=0, clip=clip)
            elif self.w.kind == "float":
                self._wq = fake_quantize_fp(w, self.w.fmt, self.cfg.fp8_scaling if self.w.bits == 8 else "none")
            else:
                self._wq = w
        return self._wq

    def act(self, x: torch.Tensor) -> torch.Tensor:
        if self.a.kind == "int":
            signed = self.calib.signed(self.name)
            return fake_quantize(x, self.a.bits, signed=signed, clip=self.act_clip)
        if self.a.kind == "float":
            scaling = self.cfg.fp8_scaling if self.a.bits == 8 else "none"
            return fake_quantize_fp(x, self.a.fmt, scaling, amax=self.calib.stats[self.name]["amax"])
        return x

    # -- MAC execution
    def conv2d(self, m, x):
        xq, wq = self.act(x), self.weight(m.weight)
        if self.cfg.accumulation == "fp32":
            y = F.conv2d(xq, wq, None, m.stride)
        else:
            y = sequential_conv2d(xq, wq, m.stride, _ROUND[self.cfg.accumulation])
        return y + m.bias.view(1, -1, 1, 1)

    def linear(self, m, x):
        xq, wq = self.act(x), self.weight(m.weight)
        if self.cfg.accumulation == "fp32":
            y = F.linear(xq, wq)
        else:
            y = sequential_gemm(xq, wq.t(), _ROUND[self.cfg.accumulation])
        return y + m.bias


def sequential_gemm(x: torch.Tensor, w: torch.Tensor, round_fn) -> torch.Tensor:
    """(P, K) @ (K, N) with the accumulator rounded after every multiply-add,
    k = 0..K-1 in order, starting from zero (RedMulE's Z buffer is cleared).
    Products of FP16/FP8 operands are exact in FP32; the sum is rounded once
    to FP32 and then to the accumulator format."""
    acc = torch.zeros(x.shape[0], w.shape[1])
    for k in range(x.shape[1]):
        acc = round_fn(acc + x[:, k:k + 1] * w[k:k + 1, :])
    return acc


def sequential_conv2d(x, w, stride, round_fn):
    cout, _, kh, kw = w.shape
    b, _, h, wd = x.shape
    cols = F.unfold(x, (kh, kw), stride=stride)          # (B, K, L), K ordered (C, kh, kw)
    cols = cols.permute(1, 0, 2).contiguous()             # (K, B, L): one contiguous slab per step
    wk = w.reshape(cout, -1)
    acc = torch.zeros(b, cout, cols.shape[2])
    for k in range(cols.shape[0]):
        acc = round_fn(acc + wk[:, k].view(1, cout, 1) * cols[k].unsqueeze(1))
    ho, wo = (h - kh) // stride[0] + 1, (wd - kw) // stride[1] + 1
    return acc.view(b, cout, ho, wo)


# ----------------------------------------------------------------- policies
LAYER_KEYS = {"weight", "activation"} | set(QuantConfig.__dataclass_fields__)


def normalize_policy(policy: dict, layers) -> dict[str, dict]:
    """Fill every MAC layer (default FP16/FP16) and validate names and values."""
    layers = list(layers)
    out = {name: {"weight": "FP16", "activation": "FP16"} for name in layers}
    for name, spec in policy.items():
        if name.startswith("_"):
            continue
        if name not in out:
            raise ValueError(f"Unknown layer '{name}'. Valid names: {', '.join(layers)}")
        spec = {"weight": spec, "activation": spec} if isinstance(spec, str) else dict(spec)
        unknown = set(spec) - LAYER_KEYS
        if unknown:
            raise ValueError(f"{name}: unknown keys {sorted(unknown)}")
        out[name].update(spec)
        parse_precision(out[name]["weight"])
        parse_precision(out[name]["activation"])
    return out


def load_policy(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def apply_policy(model, policy: dict, calib: Calibration, cfg: QuantConfig = QuantConfig()) -> dict:
    """Attach a LayerQuant to every MAC layer. Returns the normalized policy."""
    full = normalize_policy(policy, model.mac_layers)
    for name, module in model.mac_layers.items():
        spec = full[name]
        overrides = {k: v for k, v in spec.items() if k in QuantConfig.__dataclass_fields__}
        module.quant = LayerQuant(name, parse_precision(spec["weight"]), parse_precision(spec["activation"]),
                                  replace(cfg, **overrides), calib)
    return full


def clear_policy(model):
    for module in model.mac_layers.values():
        module.quant = None


def policy_signature(full: dict) -> str:
    """Compact one-line description, e.g. 'conv_1=FP8_E4M3/FP8_E4M3 conv_4=INT4/INT4'.
    Layers at FP16/FP16 with no overrides are omitted."""
    parts = []
    for name, spec in full.items():
        w, a = parse_precision(spec["weight"]).name, parse_precision(spec["activation"]).name
        extra = [f"{k}={v}" for k, v in spec.items() if k not in ("weight", "activation")]
        if (w, a) != ("FP16", "FP16") or extra:
            parts.append(f"{name}={w}/{a}" + (f"[{','.join(extra)}]" if extra else ""))
    return " ".join(parts) or "all FP16"
