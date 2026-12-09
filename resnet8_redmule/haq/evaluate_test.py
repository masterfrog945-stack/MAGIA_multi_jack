"""Report CIFAR-10 test Top-1 for chosen W4A4/W8A8 policies.

Run only for policies that the search has already fixed: the search and its
finalist ranking use held-out training images and never read test labels.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import blas_threads  # noqa: F401  (pins BLAS threads before NumPy loads)
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "jack_redmule_hw/model"))
from run_resnet8_int4 import load_test_images
from quant import MAC_NODES, QuantEvaluator, normalize_policy


def parse(text):
    if text in ("all4", "all8"):
        return [int(text[-1])] * len(MAC_NODES)
    if len(text) == len(MAC_NODES) and set(text) <= {"4", "8"}:
        return [int(c) for c in text]
    data = json.loads(Path(text).read_text(encoding="utf8"))
    return data["policy"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policies", nargs="+", help="all4, all8, ten digits of 4/8, or a policy JSON")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = load_test_images()
    evaluator = QuantEvaluator()
    archived = None
    results = []
    for text in args.policies:
        policy = parse(text)
        normalize_policy(policy)
        scores = evaluator.score_model(evaluator.model_for(policy), rows)
        predictions = scores.argmax(axis=1)
        correct = int((predictions == rows[:, 0]).sum())
        entry = {"policy": "".join(map(str, policy)), "samples": len(rows), "correct": correct,
                 "top1_percent": round(100 * correct / len(rows), 2),
                 "scores_sha256": sha256(np.ascontiguousarray(scores, dtype="<f4").tobytes()).hexdigest()}
        if entry["policy"] == "4" * len(MAC_NODES):
            # The all-W4A4 policy must reproduce the archived optimized W4A4 run.
            archive = HERE.parent / "int4/optimized_results/outputs.npz"
            archived = np.load(archive)["scores"]
            entry["matches_archived_w4a4_scores"] = bool(np.array_equal(archived, scores))
        results.append(entry)
        print(json.dumps(entry), flush=True)
    summary = {"dataset": "CIFAR-10 test", "quantization": "frozen calibration bank, no fine-tuning",
               "nodes": list(MAC_NODES), "results": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
