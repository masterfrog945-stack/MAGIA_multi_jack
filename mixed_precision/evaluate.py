"""Evaluate a precision policy on CIFAR-10.

    python evaluate.py                                        # configs/precision_policy.json on val
    python evaluate.py --policy configs/fp16_baseline.json --split test
    python evaluate.py --policy my.json --split val --accumulation fp16
    python evaluate.py --verify-onnx                          # PyTorch FP16 model vs ONNX Runtime

Splits (see data/cifar10.py): val = 5,000 test images used to choose precisions,
test = the other 5,000 test images for final numbers, test_full = all 10,000
(only for comparison with the earlier 87.12 % / 87.18 % MAGIA numbers).
Every run is compared with the all-FP16 model on the same images and appended
to results/accuracy.csv.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import math
import sys
from dataclasses import dataclass, asdict, replace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from data.cifar10 import load_splits                                    # noqa: E402
from models.resnet8 import load_model, verify_against_onnxruntime       # noqa: E402
from quantization.mixed_quant import (Calibration, QuantConfig, apply_policy, load_policy,  # noqa: E402
                                      policy_signature, ACCUMULATIONS)

RESULTS = ROOT / "results"
ACCURACY_CSV = RESULTS / "accuracy.csv"


@dataclass
class RunResult:
    split: str
    probs: np.ndarray
    logits: np.ndarray
    labels: np.ndarray
    policy: dict
    cfg: QuantConfig

    @property
    def preds(self):
        return self.probs.argmax(1)        # top-1 of the final softmax, as in the MAGIA runs

    @property
    def correct(self):
        return int((self.preds == self.labels).sum())

    @property
    def top1(self):
        return 100.0 * self.correct / len(self.labels)


def compare(run: RunResult, base: RunResult) -> dict:
    """Paired comparison on the same images."""
    if not np.array_equal(run.labels, base.labels):
        raise ValueError("Runs use different images")
    n = len(run.labels)
    ok, ok0 = run.preds == run.labels, base.preds == base.labels
    lost, gained = int((ok0 & ~ok).sum()), int((~ok0 & ok).sum())
    d = (gained - lost) / n
    var = max((gained + lost) / n - d * d, 0.0)
    lp, lq = (torch.log_softmax(torch.from_numpy(r.logits).double(), 1) for r in (base, run))
    kl = float((lp.exp() * (lp - lq)).sum(1).mean())
    return {"delta_pp": 100 * d, "ci95_pp": 100 * 1.96 * math.sqrt(var / n), "lost": lost,
            "gained": gained, "agreement_pct": 100.0 * float((run.preds == base.preds).mean()),
            "kl_vs_fp16": kl}


class Evaluator:
    def __init__(self, cfg: QuantConfig = QuantConfig(), batch: int = 500, verbose: bool = True):
        self.cfg, self.batch = cfg, batch
        self.model = load_model("checkpoint")
        self.splits = load_splits()
        self.calib = Calibration(self.model, self.splits["calib"].x)
        self._base = {}
        if verbose:
            print(f"calibrated activation ranges on {self.calib.images} training images")

    def run(self, policy: dict, split: str = "val", limit: int | None = None,
            cfg: QuantConfig | None = None) -> RunResult:
        cfg = cfg or self.cfg
        full = apply_policy(self.model, policy, self.calib, cfg)
        s = self.splits[split]
        x, y = s.x[:limit], s.y[:limit]
        probs, logits = [], []
        with torch.no_grad():
            for i in range(0, len(x), self.batch):
                p, l = self.model(torch.from_numpy(x[i:i + self.batch]).float(), return_logits=True)
                probs.append(p.numpy())
                logits.append(l.numpy())
        return RunResult(split, np.concatenate(probs), np.concatenate(logits), y, full, cfg)

    def baseline(self, split: str = "val", limit: int | None = None) -> RunResult:
        key = (split, limit)
        if key not in self._base:
            self._base[key] = self.run({}, split, limit, QuantConfig())
        return self._base[key]


def append_accuracy(rows: list[dict]):
    RESULTS.mkdir(exist_ok=True)
    fields = ["time", "label", "split", "images", "correct", "top1_pct", "delta_vs_fp16_pp", "ci95_pp",
              "lost", "gained", "agreement_pct", "kl_vs_fp16", "policy", "weight_granularity",
              "weight_clip", "act_calibration", "fp8_scaling", "accumulation"]
    new = not ACCURACY_CSV.exists()
    with ACCURACY_CSV.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerows(rows)


def result_row(label: str, run: RunResult, base: RunResult) -> dict:
    c = compare(run, base)
    return {"time": dt.datetime.now().isoformat(timespec="seconds"), "label": label, "split": run.split,
            "images": len(run.labels), "correct": run.correct, "top1_pct": round(run.top1, 2),
            "delta_vs_fp16_pp": round(c["delta_pp"], 2), "ci95_pp": round(c["ci95_pp"], 2),
            "lost": c["lost"], "gained": c["gained"], "agreement_pct": round(c["agreement_pct"], 2),
            "kl_vs_fp16": f"{c['kl_vs_fp16']:.3e}", "policy": policy_signature(run.policy), **asdict(run.cfg)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", type=Path, default=ROOT / "configs" / "precision_policy.json")
    ap.add_argument("--split", default="val", choices=["val", "test", "test_full", "calib"])
    ap.add_argument("--limit", type=int, help="only the first N images (quick checks)")
    ap.add_argument("--label", help="name stored in results/accuracy.csv")
    ap.add_argument("--accumulation", choices=ACCUMULATIONS, default="fp32")
    ap.add_argument("--weight-granularity", choices=["channel", "tensor"], default="channel")
    ap.add_argument("--weight-clip", choices=["max", "mse"], default="max")
    ap.add_argument("--act-calibration", choices=["mse", "max", "percentile"], default="mse")
    ap.add_argument("--fp8-scaling", choices=["none", "pow2"], default="none")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--verify-onnx", action="store_true", help="check the PyTorch FP16 model against ORT")
    args = ap.parse_args()

    if args.verify_onnx:
        full = load_splits()["test_full"]
        for k, v in verify_against_onnxruntime(load_model("checkpoint"), full.x, full.y).items():
            print(f"{k:22s} {v}")
        return

    cfg = QuantConfig(args.weight_granularity, args.weight_clip, args.act_calibration,
                      args.fp8_scaling, args.accumulation)
    ev = Evaluator(cfg)
    policy = load_policy(args.policy)
    run = ev.run(policy, args.split, args.limit)
    base = ev.baseline(args.split, args.limit)
    c = compare(run, base)
    print(f"policy   : {args.policy.name}  ->  {policy_signature(run.policy)}")
    print(f"config   : {asdict(cfg)}")
    print(f"split    : {args.split} ({len(run.labels)} images)")
    print(f"top-1    : {run.top1:.2f} %  ({run.correct}/{len(run.labels)})")
    print(f"FP16     : {base.top1:.2f} %  ({base.correct}/{len(base.labels)})")
    print(f"delta    : {c['delta_pp']:+.2f} pp (95% CI +-{c['ci95_pp']:.2f}); "
          f"{c['lost']} images lost, {c['gained']} gained; {c['agreement_pct']:.2f} % same prediction")
    if not args.no_save:
        append_accuracy([result_row(args.label or args.policy.stem, run, base)])
        print(f"appended to {ACCURACY_CSV.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
