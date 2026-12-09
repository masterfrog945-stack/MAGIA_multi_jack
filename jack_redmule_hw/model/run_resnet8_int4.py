"""Run the pinned optimized W4A4 ResNet-8 with Verilated Jack for every dot product."""

import argparse
import csv
import ctypes
import hashlib
import json
from pathlib import Path
import sys
import tarfile
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
JACK = ROOT / "jack_redmule_hw"
REDMULE = ROOT / "resnet8_redmule"
REFERENCE = REDMULE / "int4"
MODEL = ROOT / "resnet8_baseline/results/official/network.onnx"
DATASET = ROOT / "tmp/resnet8-cifar-10-verified.tar.gz"

sys.path.insert(0, str(REFERENCE))
from reference import MAC_NODES, ResNet8


class JackRTL:
    def __init__(self, library, threads):
        self.library = ctypes.CDLL(str(library.resolve()))
        matrix = np.ctypeslib.ndpointer(dtype=np.int32, ndim=2,
                                        flags=("C_CONTIGUOUS", "ALIGNED"))
        self.dot = self.library.jack_resnet8_int4
        self.dot.restype = ctypes.c_uint64
        self.dot.argtypes = [matrix] * 3 + [ctypes.c_int] * 5
        self.threads = threads
        self.evaluations = dict.fromkeys(MAC_NODES, 0)
        self.dot_products = dict.fromkeys(MAC_NODES, 0)
        self.verified = set()

    def __call__(self, index, activations, weights, zero_point):
        a = np.ascontiguousarray(activations, dtype=np.int32)
        w = np.ascontiguousarray(weights, dtype=np.int32)
        rows, width = a.shape
        outputs = w.shape[0]
        if width != w.shape[1] or not -8 <= zero_point <= 7:
            raise ValueError(f"Incompatible INT4 operands at node {index}")
        if not (-8 <= a.min() + zero_point and a.max() + zero_point <= 7 and
                -8 <= w.min() and w.max() <= 7):
            raise ValueError(f"Out-of-range INT4 code at node {index}")
        result = np.empty((rows, outputs), dtype=np.int32)
        count = self.dot(a, w, result, rows, outputs, width, zero_point, self.threads)
        if count != rows * outputs * ((width + 15) // 16):
            raise RuntimeError(f"Incomplete RTL evaluation at node {index}")
        self.evaluations[index] += count
        self.dot_products[index] += rows * outputs
        if index not in self.verified:
            np.testing.assert_array_equal(result, a @ w.T, err_msg=f"INT32 node {index}")
            self.verified.add(index)
        return result


def load_test_images():
    with DATASET.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != "c32a1d4ab5d03f1284b67883e8d87530":
            raise ValueError("CIFAR-10 archive hash mismatch")
    with tarfile.open(DATASET, "r:gz") as archive:
        data = archive.extractfile("cifar-10-batches-bin/test_batch.bin").read()
    return np.frombuffer(data, dtype=np.uint8).reshape(10_000, 3073)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=JACK / "build/resnet8_int4/libjack_resnet8.so")
    parser.add_argument("--limit", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not (1 <= args.limit <= 10_000 and args.batch_size > 0 and args.threads > 0):
        parser.error("expected 1–10,000 images and positive batch size and thread count")

    config = json.loads((REFERENCE / "CURRENT_W4A4.json").read_text(encoding="utf-8"))
    artifact = REFERENCE / config["artifact_directory"]
    model = ResNet8(MODEL)
    for name, key in (("weights_int4.npz", "weight_sha256"), ("calibration.json", "calibration_sha256")):
        if hashlib.sha256((artifact / name).read_bytes()).hexdigest() != config[key]:
            raise ValueError(f"Pinned W4A4 artifact hash mismatch: {name}")
    model.load_quantization(artifact)
    test = load_test_images()[:args.limit]
    labels = test[:, 0]
    jack = JackRTL(args.library, args.threads)
    print(f"Verilated Jack INT4: {len(test)} images, {args.threads} workers", flush=True)

    scores = []
    start_time = time.monotonic()
    for start in range(0, len(test), args.batch_size):
        images = test[start:start + args.batch_size, 1:].reshape(-1, 3, 32, 32)
        scores.append(model.forward(images, quantized=True, quantized_mac=jack))
        if start == 0 or start // 512 != (start + args.batch_size) // 512:
            print(f"{min(start + args.batch_size, len(test))}/{len(test)} images", flush=True)
    wall_seconds = time.monotonic() - start_time
    scores = np.concatenate(scores)
    predicted = scores.argmax(axis=1)

    with np.load(REFERENCE / config["results_directory"] / "outputs.npz") as expected:
        np.testing.assert_array_equal(expected["indices"][:len(test)], np.arange(len(test)))
        np.testing.assert_array_equal(expected["labels"][:len(test)], labels)
        reference_scores = expected["scores"][:len(test)]
        np.testing.assert_array_equal(reference_scores.argmax(axis=1), predicted)
        score_bit_matches = int(np.count_nonzero(reference_scores.view(np.uint32) == scores.view(np.uint32)))

    with (REDMULE / "results/cifar10-predictions.csv").open() as stream:
        baseline = list(csv.DictReader(stream))[:len(test)]
    np.testing.assert_array_equal([int(row["index"]) for row in baseline], np.arange(len(test)))
    np.testing.assert_array_equal([int(row["label"]) for row in baseline], labels)
    redmule_predicted = np.array([int(row["redmule_allconv"]) for row in baseline])

    correct = int(np.count_nonzero(predicted == labels))
    redmule_correct = int(np.count_nonzero(redmule_predicted == labels))
    report = {
        "backend": "Verilated jack_int_unit.sv for all Conv/Gemm dot products; host for remaining operators",
        "precision": config["precision"],
        "dataset": "CIFAR-10 test split, original order",
        "samples": len(test),
        "jack_correct": correct,
        "jack_top1_percent": 100 * correct / len(test),
        "fp16_redmule_archived_correct": redmule_correct,
        "fp16_redmule_archived_top1_percent": 100 * redmule_correct / len(test),
        "top1_difference_percentage_points": 100 * (correct - redmule_correct) / len(test),
        "predictions_equal_to_fp16_redmule": int(np.count_nonzero(predicted == redmule_predicted)),
        "w4a4_reference_score_bit_matches": score_bit_matches,
        "score_values": int(scores.size),
        "rtl_evaluations": sum(jack.evaluations.values()),
        "rtl_evaluations_per_image": sum(jack.evaluations.values()) // len(test),
        "rtl_evaluations_per_node": jack.evaluations,
        "dot_products_per_node": jack.dot_products,
        "one_image_label": int(labels[0]),
        "one_image_jack_prediction": int(predicted[0]),
        "one_image_redmule_prediction": int(redmule_predicted[0]),
        "host_inference_wall_seconds": round(wall_seconds, 3),
        "jack_network_clock_cycles": None,
        "cycle_note": "The Jack DUT is combinational; this harness does not simulate a clocked MAGIA integration.",
        "source_model_sha256": model.sha256,
    }
    payload = json.dumps(report, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
