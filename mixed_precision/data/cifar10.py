"""CIFAR-10 loading and the fixed calibration / validation / test split.

Why the validation set comes from the test set
----------------------------------------------
The MLCommons ResNet-8 weights (and the local 500-epoch retrain) were trained on
all 50,000 CIFAR-10 training images, so no training image is unseen by the
model. Precision decisions therefore use a fixed, class-balanced half of the
10,000 test images ("val", 5,000 images). The other half ("test", 5,000
images) is only used to report final policies. Calibration (activation ranges)
uses 1,000 training images: the first 100 of each class, the same images as the
earlier W4A4 experiment in resnet8_redmule/int4.

Pixels stay in the 0..255 range, NCHW, RGB, exactly as the SDK ONNX expects.
"""
from __future__ import annotations

import hashlib
import json
import tarfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE = ROOT.parent / "tmp" / "resnet8-cifar-10-verified.tar.gz"
ARCHIVE_MD5 = "c32a1d4ab5d03f1284b67883e8d87530"
CACHE = ROOT / "data" / "cifar10_cache.npz"
SPLIT_FILE = ROOT / "configs" / "data_split.json"
SPLIT_SEED = 2026
CALIB_PER_CLASS = 100
VAL_PER_CLASS = 500
CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]


def _sha(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _read_archive(archive: Path):
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != ARCHIVE_MD5:
            raise ValueError(f"{archive} is not the verified CIFAR-10 binary archive")
    with tarfile.open(archive, "r:gz") as tar:
        def batch(name):
            raw = tar.extractfile(f"cifar-10-batches-bin/{name}.bin").read()
            return np.frombuffer(raw, np.uint8).reshape(-1, 3073)
        train = np.concatenate([batch(f"data_batch_{i}") for i in range(1, 6)])
        test = batch("test_batch")
    return train, test


def _build_cache(archive: Path):
    train, test = _read_archive(archive)
    calib_idx = np.sort(np.concatenate(
        [np.flatnonzero(train[:, 0] == c)[:CALIB_PER_CLASS] for c in range(10)]))
    np.savez_compressed(
        CACHE,
        calib_idx=calib_idx,
        calib_x=train[calib_idx, 1:].reshape(-1, 3, 32, 32),
        calib_y=train[calib_idx, 0],
        test_x=test[:, 1:].reshape(-1, 3, 32, 32),
        test_y=test[:, 0],
        archive_md5=np.array(ARCHIVE_MD5),
    )


def _make_split(test_y: np.ndarray):
    rng = np.random.default_rng(SPLIT_SEED)
    val = []
    for c in range(10):
        members = np.flatnonzero(test_y == c)
        val.append(np.sort(rng.choice(members, VAL_PER_CLASS, replace=False)))
    val = np.sort(np.concatenate(val))
    test = np.setdiff1d(np.arange(len(test_y)), val)
    return val, test


@dataclass
class Split:
    name: str
    x: np.ndarray        # uint8, (N, 3, 32, 32)
    y: np.ndarray        # uint8, (N,)
    indices: np.ndarray  # row index inside its CIFAR-10 batch file(s)
    source: str


def load_splits(archive: Path | None = None) -> dict[str, Split]:
    """Return {"calib", "val", "test", "test_full"} splits (cached after first call)."""
    archive = Path(archive) if archive else DEFAULT_ARCHIVE
    if not CACHE.exists():
        if not archive.exists():
            raise FileNotFoundError(
                f"CIFAR-10 archive not found at {archive}. Pass --cifar /path/to/"
                "cifar-10-binary.tar.gz (MD5 c32a1d4a...)")
        _build_cache(archive)
    with np.load(CACHE) as d:
        calib_idx, calib_x, calib_y = d["calib_idx"], d["calib_x"], d["calib_y"]
        test_x, test_y = d["test_x"], d["test_y"]

    val_idx, test_idx = _make_split(test_y)
    record = {
        "seed": SPLIT_SEED,
        "archive_md5": ARCHIVE_MD5,
        "calibration": {"source": "train (data_batch_1..5 concatenated)",
                        "rule": f"first {CALIB_PER_CLASS} images of each class",
                        "count": int(len(calib_idx)), "sha256": _sha(calib_idx),
                        "indices": calib_idx.tolist()},
        "val": {"source": "test_batch", "rule": f"{VAL_PER_CLASS} random images per class",
                "count": int(len(val_idx)), "sha256": _sha(val_idx), "indices": val_idx.tolist()},
        "test": {"source": "test_batch", "rule": "the remaining test images",
                 "count": int(len(test_idx)), "sha256": _sha(test_idx), "indices": test_idx.tolist()},
    }
    if SPLIT_FILE.exists():
        frozen = json.loads(SPLIT_FILE.read_text())
        for key in ("calibration", "val", "test"):
            if frozen[key]["sha256"] != record[key]["sha256"]:
                raise ValueError(f"Split '{key}' differs from the frozen {SPLIT_FILE}")
    else:
        SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
        SPLIT_FILE.write_text(json.dumps(record, indent=1) + "\n")

    return {
        "calib": Split("calib", calib_x, calib_y, calib_idx, "train"),
        "val": Split("val", test_x[val_idx], test_y[val_idx], val_idx, "test"),
        "test": Split("test", test_x[test_idx], test_y[test_idx], test_idx, "test"),
        "test_full": Split("test_full", test_x, test_y, np.arange(len(test_y)), "test"),
    }


if __name__ == "__main__":
    for name, s in load_splits().items():
        counts = np.bincount(s.y, minlength=10).tolist()
        print(f"{name:9s} {len(s.y):6d} images from {s.source:5s}  per class {counts}")
