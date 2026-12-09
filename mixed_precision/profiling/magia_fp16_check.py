"""Does FP16 accumulation explain MAGIA's 87.12 % vs ONNX Runtime's 87.18 %?

    python profiling/magia_fp16_check.py

Runs all 10,000 CIFAR-10 test images twice: FP32 accumulation (ONNX-Runtime
like) and FP16 sequential accumulation in every MAC layer (as the GVSoC
RedMulE and Spatz FP16 kernels do). Both are compared image by image with the
GVSoC predictions in ../resnet8_redmule/results/cifar10-predictions.csv.
Writes results/magia_fp16_check.json.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluate import Evaluator           # noqa: E402

MAGIA_CSV = ROOT.parent / "resnet8_redmule" / "results" / "cifar10-predictions.csv"


def main():
    rows = list(csv.DictReader(MAGIA_CSV.open()))
    idx = np.array([int(r["index"]) for r in rows])
    magia = np.array([int(r["redmule_allconv"]) for r in rows])[np.argsort(idx)]
    golden = np.array([int(r["golden"]) for r in rows])[np.argsort(idx)]
    ev = Evaluator()
    labels = ev.splits["test_full"].y
    if not np.array_equal(np.array([int(r["label"]) for r in rows])[np.argsort(idx)], labels):
        raise ValueError("Label order differs from the MAGIA prediction file")
    report = {"images": int(len(labels)),
              "magia_redmule_correct": int((magia == labels).sum()),
              "ort_golden_correct": int((golden == labels).sum())}
    for name, policy in (("fp32_accumulation", {}),
                         ("fp16_accumulation", {l: {"accumulation": "fp16"} for l in ev.model.mac_layers})):
        t0 = time.time()
        pred = ev.run(policy, "test_full").preds
        report[name] = {"correct": int((pred == labels).sum()),
                        "same_prediction_as_magia": int((pred == magia).sum()),
                        "same_prediction_as_ort_golden": int((pred == golden).sum()),
                        "seconds": round(time.time() - t0, 1)}
        print(name, report[name], flush=True)
    print(json.dumps(report, indent=1))
    (ROOT / "results" / "magia_fp16_check.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
