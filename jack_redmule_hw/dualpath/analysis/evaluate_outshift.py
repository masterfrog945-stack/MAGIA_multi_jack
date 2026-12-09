"""CIFAR-10 test Top-1 of the eight integer policies with one RedMulE job per block.

With the dual-path RedMulE, a W8A8 block no longer needs the INT16-safe plan of the in-FMA
unit (2 to 8 jobs of K chunks and activation bit-planes): the INT32 sum stays inside the
engine and the output stage returns sat16(floor(acc / 2^s + 1/2)), with s per layer the
smallest shift that cannot saturate (clocked/generate_haq_fixture.py: out_shift_plan). The
core scales the result back by 2^s, so each MAC sum is rounded to a multiple of 2^s. This
script measures what that rounding costs on the 10,000 test images, next to the exact
evaluation (same quantizer, same frozen calibration bank as resnet8_redmule/haq/evaluate_test.py,
whose archived scores the exact pass must reproduce).

usage: python evaluate_outshift.py [POLICY ...] [--output JSON]
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "jack_redmule_hw/clocked"))
sys.path.insert(0, str(ROOT / "resnet8_redmule/haq"))
sys.path.insert(0, str(ROOT / "jack_redmule_hw/model"))
import blas_threads  # noqa: E402,F401  (pins BLAS threads before NumPy loads)
import numpy as np  # noqa: E402
from generate_haq_fixture import apply_out_shift, out_shift_plan  # noqa: E402
from quant import MAC_NODES, QuantEvaluator  # noqa: E402
from run_resnet8_int4 import load_test_images  # noqa: E402

POLICIES = ["4444444444", "8444484448", "8448884448", "4848484848", "8488884448",
            "8448888888", "8888888448", "8888888888"]
ARCHIVE = ROOT / "resnet8_redmule/haq/results/test_accuracy_latency.json"


def digest(scores):
    return sha256(np.ascontiguousarray(scores, dtype="<f4").tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policies", nargs="*", default=POLICIES)
    parser.add_argument("--output", type=Path, default=HERE.parent / "results/outshift/accuracy.json")
    args = parser.parse_args()
    archived = {r["policy"]: r for r in json.loads(ARCHIVE.read_text(encoding="utf8"))["results"]}
    rows = load_test_images()
    labels = rows[:, 0]
    evaluator = QuantEvaluator()
    results = []
    for text in args.policies:
        policy = [int(c) for c in ("4" * 10 if text == "all4" else "8" * 10 if text == "all8" else text)]
        model = evaluator.model_for(policy)
        shifts = {i: out_shift_plan(model.weights[i]["q"], model.modes[i][0])[2] for i in MAC_NODES}
        exact = evaluator.score_model(model, rows)
        exact_dot = model._integer_dot

        def shifted_dot(index, matrix, kernel, exact_dot=exact_dot, shifts=shifts):
            return apply_out_shift(exact_dot(index, matrix, kernel), shifts[index])

        model._integer_dot = shifted_dot       # instance attribute: this model only
        shifted = evaluator.score_model(model, rows)
        pe, ps = exact.argmax(axis=1), shifted.argmax(axis=1)
        name = "".join(map(str, policy))
        ref = archived.get(name, {})
        entry = {
            "policy": name, "samples": len(rows),
            "out_shift": {str(i): shifts[i] for i in MAC_NODES},
            "exact_correct": int((pe == labels).sum()),
            "exact_top1_percent": round(100 * float((pe == labels).mean()), 2),
            "exact_matches_archive": ref.get("scores_sha256") == digest(exact),
            "archived_top1_percent": ref.get("top1_percent"),
            "shifted_correct": int((ps == labels).sum()),
            "shifted_top1_percent": round(100 * float((ps == labels).mean()), 2),
            "predictions_changed": int((pe != ps).sum()),
            "shifted_scores_sha256": digest(shifted),
        }
        entry["delta_points"] = round(entry["shifted_top1_percent"] - entry["exact_top1_percent"], 2)
        results.append(entry)
        print(json.dumps(entry), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "dataset": "CIFAR-10 test", "quantization": "frozen calibration bank, no fine-tuning",
        "output_stage": "sat16(floor(acc / 2^s + 1/2)) * 2^s, s per layer from out_shift_plan",
        "results": results}, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
