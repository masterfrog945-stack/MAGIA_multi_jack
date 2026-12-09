"""Audit saved results, splits, precision and hashes without rerunning inference."""
import csv
import hashlib
import json
import platform
import tarfile
import numpy as np
import onnx
from reference import MAC_NODES, ResNet8
from optimize import HERE, ROOT, MODEL, dataset


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    out = HERE / "optimized_results"
    selection = json.loads((out / "selection.json").read_text())
    artifact = HERE / selection["chosen"]
    assert digest(artifact / "weights_int4.npz") == selection["weight_sha256"]
    assert digest(artifact / "calibration.json") == selection["calibration_sha256"]
    assert digest(MODEL) == selection["source_model_sha256"]
    model = ResNet8(MODEL)
    metadata = model.load_quantization(artifact)
    data, cal, val = dataset()
    np.testing.assert_array_equal(cal, metadata["calibration"]["indices"])
    np.testing.assert_array_equal(val, metadata["calibration"]["validation_indices"])
    assert len(cal) == len(set(cal)) == len(val) == len(set(val)) == 1000
    assert not set(cal) & set(val)
    assert np.all(np.bincount(data[cal, 0], minlength=10) == 100)
    assert np.all(np.bincount(data[val, 0], minlength=10) == 100)
    for name, report in selection["validation"].items():
        with np.load(HERE / name / "validation_outputs.npz") as a:
            np.testing.assert_array_equal(a["indices"], val)
            np.testing.assert_array_equal(a["labels"], data[val, 0])
            assert int((a["scores"].argmax(1) == a["labels"]).sum()) == report["correct"]
    assert selection["chosen"] == max(selection["validation"], key=lambda n: selection["validation"][n]["correct"])
    assert tuple(model.weights) == MAC_NODES
    for i, weight in model.weights.items():
        assert weight["q"].dtype == np.int32 and weight["q"].min() >= -7 and weight["q"].max() <= 7
        assert weight["packed"].dtype == np.uint8
        assert weight["packed"].size == (weight["q"].size + 1)//2
        assert np.isfinite(weight["scale"]).all() and np.all(weight["scale"] > 0)
        p = model.activation[str(i)]
        assert np.isfinite(p["scale"]) and p["scale"] > 0 and -8 <= p["zero_point"] <= 7
        assert np.isfinite(model.bias_correction[i]).all()
    with tarfile.open(ROOT / "tmp/resnet8-cifar-10-verified.tar.gz", "r:gz") as tar:
        labels = np.frombuffer(tar.extractfile("cifar-10-batches-bin/test_batch.bin").read(), np.uint8).reshape(-1, 3073)[:, 0]
    with (out / "predictions.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(labels) == 10000
    np.testing.assert_array_equal([int(r["index"]) for r in rows], np.arange(10000))
    np.testing.assert_array_equal([int(r["label"]) for r in rows], labels)
    with np.load(out / "outputs.npz") as a:
        np.testing.assert_array_equal(a["indices"], np.arange(10000))
        np.testing.assert_array_equal(a["labels"], labels)
        assert a["scores"].shape == a["fp32_scores"].shape == (10000, 10)
        assert np.isfinite(a["scores"]).all() and np.isfinite(a["fp32_scores"]).all()
        np.testing.assert_array_equal(a["scores"].argmax(1), [int(r["w4a4_optimized"]) for r in rows])
        np.testing.assert_array_equal(a["fp32_scores"].argmax(1), [int(r["fp32_interpreter"]) for r in rows])
    counts = {key: sum(int(r[key]) == int(r["label"]) for r in rows)
              for key in ("w4a4_original", "w4a4_optimized", "fp32_interpreter", "golden", "spatz", "redmule_allconv")}
    accuracy = json.loads((out / "accuracy.json").read_text())
    assert counts["w4a4_original"] == accuracy["original_correct"] == 5071
    assert counts["w4a4_optimized"] == accuracy["optimized_correct"] == 8341
    assert counts["fp32_interpreter"] == accuracy["fp32_interpreter_correct"] == 8717
    assert counts["golden"] == 8718 and counts["spatz"] == counts["redmule_allconv"] == 8712
    class_counts = [sum(int(r["label"]) == c and int(r["w4a4_optimized"]) == c for r in rows) for c in range(10)]
    assert class_counts == accuracy["per_class_correct"]
    report = dict(checked_test_samples=10000, train_calibration_samples=1000, train_validation_samples=1000,
                  disjoint_training_splits=True, saved_predictions_match_scores=True,
                  selected_artifact_hashes_match=True, correct=counts,
                  weight_values=sum(w["q"].size for w in model.weights.values()),
                  packed_weight_bytes=sum(w["packed"].nbytes for w in model.weights.values()),
                  mac_nodes=list(MAC_NODES), python=platform.python_version(), numpy=np.__version__, onnx=onnx.__version__)
    (out / "audit.json").write_text(json.dumps(report, indent=2)+"\n")
    files = [p for pattern in ("*.py", "*.md", "CURRENT_W4A4.json", "optimized_bias/*", "optimized_reconstruct/*", "optimized_results/*", "diagnostics/*")
             for p in HERE.glob(pattern) if p.is_file() and p != out / "manifest.json"]
    manifest = dict(source_model_sha256=digest(MODEL), files_sha256={p.relative_to(HERE).as_posix(): digest(p) for p in sorted(set(files))})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
