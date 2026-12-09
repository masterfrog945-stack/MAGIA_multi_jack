"""Host-side checks for the six FP8 (E4M3) deployment steps on MAGIA / RedMulE.

    python profiling/fp8_deployment_check.py

Nothing here runs on MAGIA or GVSoC: the pinned SDK only programs RedMulE in
FP16 (see FP8_DEPLOYMENT_STATUS.md). The script measures, on the host, what
each step would do to the real ResNet-8 tensors:

1 input conversion   FP16 conv inputs -> FP8 E4M3 over the 5,000 val images
2 weight conversion  the nine FP16 weight tensors -> FP8 codes (saved, round-trip checked)
3 buffer allocation  per-tile L1 bytes of the RedMulE operands, FP16 vs FP8
4 accelerator config (no host test; code evidence only)
5 output conversion  FP8 -> FP16 exactness, and accuracy if Z is stored as FP8
6 golden comparison  element-wise error of emulated FP8 GEMMs vs an exact reference,
                     CIFAR-10 test image 0 (the image of the MAGIA cifar-0 replay)

Outputs: results/fp8_deployment/{summary.json, weights.csv, inputs.csv,
buffers.csv, outputs.csv, golden.csv, weights_fp8_e4m3.npz}
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluate import Evaluator, compare                                          # noqa: E402
from profiling.layer_info import layer_table                                     # noqa: E402
from quantization.fp_quant import (FP8_E4M3, decode_fp8, encode_fp8,            # noqa: E402
                                   gvsoc_fp8_e4m3, quantize_float)
from quantization.mixed_quant import apply_policy, clear_policy, sequential_conv2d  # noqa: E402

OUT = ROOT / "results" / "fp8_deployment"
CONVS = [f"conv_{i}" for i in range(9)]
MIN_NORMAL, MAX = FP8_E4M3.min_normal, FP8_E4M3.max_value


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def conversion_stats(x: torch.Tensor, q: torch.Tensor) -> dict:
    nz = x != 0
    rel = ((q - x).abs() / x.abs())[nz]
    return {"elements": int(x.numel()), "nonzero": int(nz.sum()),
            "saturated_gt_240": int((x.abs() > MAX).sum()),
            "subnormal": int(((q.abs() < MIN_NORMAL) & (q != 0)).sum()),
            "flushed_to_zero": int((nz & (q == 0)).sum()),
            "max_abs_error": float((q - x).abs().max()),
            "mean_rel_error_pct": float(100 * rel.mean()) if rel.numel() else 0.0,
            "max_rel_error_pct": float(100 * rel.max()) if rel.numel() else 0.0}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_grad_enabled(False)
    ev = Evaluator()
    model = ev.model
    convs = {c: model.layers[c] for c in CONVS}
    summary = {"format": "FP8 E4M3, IEEE-style (bias 7, max 240), round to nearest even, saturating"}

    # ---------------------------------------------------------------- 2 weights
    rows, arrays = [], {}
    for c, m in convs.items():
        w = m.weight.reshape(m.weight.shape[0], -1)            # (C_out, C_in*kh*kw), K order (C, kh, kw)
        q = quantize_float(w, FP8_E4M3)
        codes = encode_fp8(q, FP8_E4M3)
        back = torch.from_numpy(decode_fp8(codes, FP8_E4M3))
        if not torch.equal(back, q):
            raise AssertionError(f"{c}: FP8 encode/decode round trip failed")
        arrays[f"{c}_codes"] = codes
        rows.append({"layer": c, "onnx_node": m.onnx_index, "shape_MxK": f"{w.shape[0]}x{w.shape[1]}",
                     **conversion_stats(w, q), "max_abs_weight": float(w.abs().max()),
                     "bytes_fp16": 2 * w.numel(), "bytes_fp8": w.numel(), "roundtrip_bit_exact": True})
    np.savez(OUT / "weights_fp8_e4m3.npz", **arrays)
    write_csv("weights.csv", rows)
    summary["weights"] = {k: sum(r[k] for r in rows) for k in
                          ("elements", "saturated_gt_240", "subnormal", "flushed_to_zero", "bytes_fp16", "bytes_fp8")}
    summary["weights"]["mean_rel_error_pct_by_layer"] = {r["layer"]: round(r["mean_rel_error_pct"], 2) for r in rows}

    # ---------------------------------------------------------------- 1 inputs (val, 5,000 images)
    acc = {c: {"elements": 0, "nonzero": 0, "saturated_gt_240": 0, "subnormal": 0, "flushed_to_zero": 0,
               "rel_sum": 0.0, "max_rel": 0.0, "max_abs_input": 0.0} for c in CONVS}

    def hook(c):
        def fn(_m, args):
            x = args[0]
            q = quantize_float(x, FP8_E4M3)
            s = conversion_stats(x, q)
            a = acc[c]
            for k in ("elements", "nonzero", "saturated_gt_240", "subnormal", "flushed_to_zero"):
                a[k] += s[k]
            a["rel_sum"] += s["mean_rel_error_pct"] * s["nonzero"]
            a["max_rel"] = max(a["max_rel"], s["max_rel_error_pct"])
            a["max_abs_input"] = max(a["max_abs_input"], float(x.abs().max()))
        return fn

    clear_policy(model)
    handles = [m.register_forward_pre_hook(hook(c)) for c, m in convs.items()]
    val = ev.splits["val"]
    for i in range(0, len(val.x), 500):
        model(torch.from_numpy(val.x[i:i + 500]).float())
    for h in handles:
        h.remove()
    rows = []
    for c in CONVS:
        a = acc[c]
        rows.append({"layer": c, "images": len(val.x), "elements": a["elements"], "nonzero": a["nonzero"],
                     "max_abs_input": a["max_abs_input"], "saturated_gt_240": a["saturated_gt_240"],
                     "saturated_pct": 100 * a["saturated_gt_240"] / a["elements"],
                     "subnormal": a["subnormal"], "flushed_to_zero": a["flushed_to_zero"],
                     "mean_rel_error_pct": a["rel_sum"] / max(a["nonzero"], 1), "max_rel_error_pct": a["max_rel"]})
    write_csv("inputs.csv", rows)
    summary["inputs"] = {r["layer"]: {"max_abs": r["max_abs_input"], "saturated_pct": round(r["saturated_pct"], 4),
                                      "mean_rel_error_pct": round(r["mean_rel_error_pct"], 2)} for r in rows}

    # ---------------------------------------------------------------- 3 buffers per tile
    rows = []
    align = lambda b: math.ceil(b / 32) * 32                   # allconv aligns RedMulE operands to 32 bytes
    for l in layer_table(ROOT / "models" / "resnet8_fp16.onnx"):
        if not l["on_redmule"]:
            continue
        m_, k, n = l["redmule_M"], l["redmule_K"], l["redmule_N_per_tile"]
        for name, (ein, eout) in {"FP16": (2, 2), "FP8 in, FP16 out": (1, 2), "FP8 in, FP8 out": (1, 1)}.items():
            a_b, b_b, z_b = align(m_ * k * ein), align(k * n * ein), align(m_ * n * eout)
            rows.append({"layer": l["layer"], "M": m_, "K_padded": k, "N_per_tile": n, "config": name,
                         "A_weights_bytes": a_b, "B_im2col_bytes": b_b, "Z_output_bytes": z_b,
                         "total_bytes": a_b + b_b + z_b})
    write_csv("buffers.csv", rows)
    summary["buffers_max_per_tile"] = {cfg: max(r["total_bytes"] for r in rows if r["config"] == cfg)
                                       for cfg in ("FP16", "FP8 in, FP16 out", "FP8 in, FP8 out")}

    # ---------------------------------------------------------------- 5 output conversion
    grid = decode_fp8(np.arange(256, dtype=np.uint8), FP8_E4M3)
    finite = grid[np.isfinite(grid)]
    summary["fp8_to_fp16_exact"] = bool(np.array_equal(finite.astype(np.float16).astype(np.float32), finite))
    base = ev.baseline("val")
    rows = []
    for c in CONVS:
        for out_fmt in ("FP16", "FP8"):
            apply_policy(model, {c: {"weight": "FP8_E4M3", "activation": "FP8_E4M3"}}, ev.calib)
            lq, sat = model.layers[c].quant, [0, 0]
            if out_fmt == "FP8":
                def conv2d(m, x, lq=lq, sat=sat):
                    y = F.conv2d(lq.act(x), lq.weight(m.weight), None, m.stride)
                    sat[0] += int((y.abs() > MAX).sum())
                    sat[1] += y.numel()
                    return quantize_float(y, FP8_E4M3) + m.bias.view(1, -1, 1, 1)
                lq.conv2d = conv2d
            probs, logits = [], []
            for i in range(0, len(val.x), 500):
                p, lg = model(torch.from_numpy(val.x[i:i + 500]).float(), return_logits=True)
                probs.append(p.numpy())
                logits.append(lg.numpy())
            from evaluate import RunResult
            run = RunResult("val", np.concatenate(probs), np.concatenate(logits), val.y, {}, ev.cfg)
            cmp = compare(run, base)
            rows.append({"layer": c, "inputs": "FP8 E4M3", "accumulate": "FP32", "output_stored_as": out_fmt,
                         "val_top1": round(run.top1, 2), "delta_pp": round(cmp["delta_pp"], 2),
                         "ci95_pp": round(cmp["ci95_pp"], 2),
                         "outputs_saturated_pct": round(100 * sat[0] / sat[1], 4) if sat[1] else ""})
            print(f"  output {out_fmt:4s} {c}: val {run.top1:.2f} ({cmp['delta_pp']:+.2f} pp)", flush=True)
    clear_policy(model)
    write_csv("outputs.csv", rows)

    # ---------------------------------------------------------------- 6 golden (test image 0)
    image = torch.from_numpy(ev.splits["test_full"].x[:1]).float()
    captured = {}
    handles = [m.register_forward_pre_hook(lambda _m, a, c=c: captured.__setitem__(c, a[0].clone()))
               for c, m in convs.items()]
    model(image)
    for h in handles:
        h.remove()
    rows = []
    modes = {"FP8 in, FP16 accumulate (RedMulE design)": lambda t: t.half().float(),
             "FP8 in, FP8 accumulate, correct rounding": lambda t: quantize_float(t, FP8_E4M3),
             "FP8 in, FP8 accumulate, GVSoC as implemented": gvsoc_fp8_e4m3}
    for c, m in convs.items():
        x = F.pad(captured[c], m.pad_lrtb) if any(m.pad_lrtb) else captured[c]
        xq, wq = quantize_float(x, FP8_E4M3), quantize_float(m.weight, FP8_E4M3)
        cases = [("FP16 in, FP16 accumulate (current FP16 baseline)", x, m.weight, lambda t: t.half().float())]
        cases += [(name, xq, wq, rnd) for name, rnd in modes.items()]
        for name, xin, win, rnd in cases:
            # reference = exact (float64) sum of the products of the SAME rounded operands
            ref = F.conv2d(xin.double(), win.double(), None, m.stride)
            y = sequential_conv2d(xin, win, m.stride, rnd).double()
            finite = torch.isfinite(y)
            err = (y - ref).abs()
            fp16_ulp = torch.ldexp(torch.ones_like(ref), (torch.frexp(ref.abs())[1] - 11).clamp(min=-24))
            ulps = torch.where(finite, err / fp16_ulp, torch.full_like(err, float("inf")))
            rel_l2 = float(torch.linalg.norm(torch.where(finite, y - ref, torch.zeros_like(y))) /
                           torch.linalg.norm(ref))
            rows.append({"layer": c, "mode": name, "elements": int(ref.numel()),
                         "nonfinite": int((~finite).sum()),
                         "max_abs_error": float(err[finite].max()) if finite.any() else float("inf"),
                         "relative_l2_error_pct": 100 * rel_l2,
                         "max_error_fp16_ulp": float(ulps.max()),
                         "over_120_fp16_ulp": int((ulps > 120).sum()),
                         "over_120_fp16_ulp_pct": 100 * float((ulps > 120).float().mean())})
        print(f"  golden {c} done", flush=True)
    write_csv("golden.csv", rows)
    summary["golden_image"] = "CIFAR-10 test index 0"
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
