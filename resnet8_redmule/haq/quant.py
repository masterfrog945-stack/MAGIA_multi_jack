"""Numerical reference for per-layer integer precision on the pinned MAGIA ResNet-8.

The frozen calibration bank uses training images only. Integer MACs have INT32
semantics; post-ops, residual merges and re-scaling follow the FP32 W4 reference.
The search may reuse the bank cheaply and recalibrate the selected policy on its
own activations. W4A4 layers start from the archived reconstructed parameters.
"""
from copy import copy
import hashlib
import json
from numbers import Integral
from pathlib import Path
import sys

import blas_threads  # noqa: F401  (pins BLAS threads before NumPy loads)
import numpy as np

INT4 = Path(__file__).resolve().parents[1] / "int4"
sys.path.insert(0, str(INT4))
from optimize import MODEL, dataset
from reference import MAC_NODES, RangeCollector, ResNet8, pack_int4


def normalize_policy(policy):
    if len(policy) != len(MAC_NODES):
        raise ValueError("Specify (weight_bits, activation_bits) for each of the ten MAC nodes")
    result = []
    for action in policy:
        pair = (action, action) if isinstance(action, Integral) else tuple(action)
        if len(pair) != 2 or any(not isinstance(v, Integral) or v < 2 or v > 8 for v in pair):
            raise ValueError(f"Expected two integer widths from 2 through 8, got {action!r}")
        result.append(tuple(int(v) for v in pair))
    return tuple(result)


def pack_weights(codes, bits):
    if bits == 4:
        return pack_int4(codes)
    values = codes.ravel().astype(np.int8).view(np.uint8)
    if bits == 8:
        return values.copy()
    shifts = np.arange(bits, dtype=np.uint8)
    return np.packbits((values[:, None] >> shifts) & 1, bitorder="little")


def calibrate_range(observer, bits):
    """Fit an affine quantizer by training-sample MSE using ties-to-even rounding."""
    lower = -(1 << (bits - 1))
    upper = -lower - 1
    samples = np.concatenate(observer.samples)
    best_error = np.inf
    for ratio in np.linspace(0.2, 1, 41):
        low = min(0.0, observer.low) * ratio
        high = max(0.0, observer.high) * ratio
        scale = np.float32((high - low) / (upper - lower) if high > low else 1)
        zero = int(np.clip(np.rint(lower - low / scale), lower, upper))
        codes = np.clip(np.rint(samples / scale) + zero, lower, upper)
        error = float(np.mean(np.square((codes - zero) * scale - samples), dtype=np.float64))
        if error < best_error:
            best_error = error
            best = dict(scale=float(scale), zero_point=zero, min=low, max=high,
                        observed_min=observer.low, observed_max=observer.high,
                        clipping_ratio=float(ratio), reconstruction_mse=error)
    return best


class MixedResNet8(ResNet8):
    def _activation_codes(self, index, x, parameters):
        lower = -(1 << (self.modes[index][1] - 1))
        return np.clip(np.rint(x / np.float32(parameters["scale"])) + parameters["zero_point"],
                       lower, -lower - 1).astype(np.int8)

    def _integer_dot(self, index, matrix, kernel):
        # A row-sum bound also bounds every possible partial sum. Binary32 is
        # exactly integral through 2**24. Above that bound, use integer GEMM.
        if self.weights[index]["accumulator_abs_bound"] <= (1 << 24):
            return (matrix.astype(np.float32) @ self.weights[index]["kernel_f32"].T).astype(np.int32)
        return super()._integer_dot(index, matrix, kernel)


def _balanced_subset(rows, indices, count):
    if not isinstance(count, Integral) or not 1 <= count <= len(indices):
        raise ValueError(f"Expected a sample count from 1 through {len(indices)}")
    by_class = [indices[rows[indices, 0] == label] for label in range(10)]
    return np.stack(by_class, axis=1).ravel()[:count]


class _SingleObserver:
    """Expose one selected layer to the existing graph observer interface."""
    def __init__(self, index):
        self.index = index
        self.observer = RangeCollector()

    def __getitem__(self, index):
        return self.observer if index == self.index else self

    def observe(self, value):
        pass


class QuantEvaluator:
    def __init__(self, calibration_count=1000, validation_count=1000):
        pinned = json.loads((INT4 / "CURRENT_W4A4.json").read_text())
        art = INT4 / pinned["artifact_directory"]
        for filename, key in (("weights_int4.npz", "weight_sha256"),
                              ("calibration.json", "calibration_sha256")):
            if hashlib.sha256((art / filename).read_bytes()).hexdigest() != pinned[key]:
                raise ValueError(f"Pinned W4A4 artifact mismatch: {filename}")
        self.template = MixedResNet8(MODEL)
        metadata = self.template.load_quantization(art)
        self.rows, cal, val = dataset()
        if (cal.tolist() != metadata["calibration"]["indices"] or
                val.tolist() != metadata["calibration"]["validation_indices"]):
            raise ValueError("Dataset selection differs from the archived train/validation split")
        self.calibration_indices = _balanced_subset(self.rows, cal, calibration_count)
        self.validation_indices = _balanced_subset(self.rows, val, validation_count)
        self._weight_bank = {}
        self._activation_bank = {}
        self._observers = None

    @staticmethod
    def _images(rows):
        return rows[:, 1:].reshape(-1, 3, 32, 32).astype(np.float32)

    def _collect(self, model, observers, stop_at=None):
        for start in range(0, len(self.calibration_indices), 32):
            indices = self.calibration_indices[start:start + 32]
            model.forward(self._images(self.rows[indices]), quantized=model is not self.template,
                          observers=observers, stop_at=stop_at)

    def _activation(self, index, bits, pair):
        if pair == (4, 4):
            return self.template.activation[str(index)]
        if self._observers is None:
            self._observers = {i: RangeCollector() for i in MAC_NODES}
            self._collect(self.template, self._observers)
        key = index, bits
        if key not in self._activation_bank:
            self._activation_bank[key] = calibrate_range(self._observers[index], bits)
        return self._activation_bank[key]

    def _weight(self, index, pair):
        key = (index, pair)
        if key in self._weight_bank:
            return self._weight_bank[key]
        wb, ab = pair
        weight = self.template.weights[index].copy()
        if pair != (4, 4):
            # New modes start from the common source checkpoint. W4A4 uses the
            # archived pair's jointly reconstructed weights and bias correction.
            hi = (1 << (wb - 1)) - 1
            matrix = weight["float"]
            scales = np.maximum(np.max(np.abs(matrix), axis=1) / hi, np.finfo(np.float32).tiny)
            codes = np.clip(np.rint(matrix / scales[:, None]), -hi, hi).astype(np.int32)
            weight.update(scale=scales, q=codes, packed=pack_weights(codes, wb))
        kernel = weight["q"]
        max_sum = int(np.abs(kernel).sum(axis=1, dtype=np.int64).max())
        weight["accumulator_abs_bound"] = ((1 << ab) - 1) * max_sum
        if weight["accumulator_abs_bound"] > np.iinfo(np.int32).max:
            raise ValueError(f"Potential INT32 overflow at MAC node {index}")
        weight["kernel_f32"] = kernel.astype(np.float32)
        self._weight_bank[key] = weight
        return weight

    def model_for(self, policy, recalibrate=False):
        policy = normalize_policy(policy)
        model = copy(self.template)
        model.modes = dict(zip(MAC_NODES, policy))
        model.weights = {i: self._weight(i, pair) for i, pair in model.modes.items()}
        model.activation = {str(i): self._activation(i, pair[1], pair)
                            for i, pair in model.modes.items()}
        model.bias_correction = {i: self.template.bias_correction[i]
                                 if pair == (4, 4) else np.zeros_like(model.weights[i]["scale"])
                                 for i, pair in model.modes.items()}
        if recalibrate:
            prefix_changed = False
            for i, pair in model.modes.items():
                prefix_changed |= pair != (4, 4)
                if prefix_changed:
                    selected = _SingleObserver(i)
                    self._collect(model, selected, stop_at=i)
                    model.activation[str(i)] = calibrate_range(selected.observer, pair[1])
        return model

    def score_model(self, model, rows):
        if not len(rows):
            raise ValueError("At least one image is required")
        return np.concatenate([model.forward(self._images(rows[i:i+32]), quantized=True)
                               for i in range(0, len(rows), 32)])

    def scores(self, policy, rows):
        return self.score_model(self.model_for(policy), rows)

    def evaluate(self, policy, limit=None):
        if limit is not None and not 1 <= limit <= len(self.validation_indices):
            raise ValueError("Validation limit exceeds selected sample count")
        rows = self.rows[self.validation_indices[:limit]]
        return float(np.mean(self.scores(policy, rows).argmax(axis=1) == rows[:, 0]))
