"""W4A4 Conv/Gemm interpreter for the pinned ResNet-8 ONNX graph.

Signed INT4 operands are unpacked to int32 before integer matrix multiplication.
Bias, rescaling, BN, residual addition, activation, pooling and softmax use FP32.
The supported graph is intentionally restricted and unexpected attributes fail.
"""
from pathlib import Path
import hashlib
import json

import numpy as np
import onnx
from onnx import helper, numpy_helper


MODEL_SHA256 = "d3429b37be86245841473548a6679cacf1f3b3b73925b8ee16b18efa342d4316"
MAC_NODES = (0, 3, 6, 10, 11, 14, 18, 19, 22, 28)


def pack_int4(values):
    """Two's-complement nibbles, even index in low nibble, odd in high."""
    values = np.asarray(values)
    if not np.issubdtype(values.dtype, np.integer) or np.any(values < -8) or np.any(values > 7):
        raise ValueError("Signed INT4 packing requires integer values in [-8, 7]")
    flat = values.reshape(-1).astype(np.int8)
    if flat.size % 2:
        flat = np.pad(flat, (0, 1))
    unsigned = flat.view(np.uint8) & 15
    return unsigned[::2] | (unsigned[1::2] << 4)


def unpack_int4(packed, shape):
    count = int(np.prod(shape))
    packed = np.asarray(packed, dtype=np.uint8).reshape(-1)
    if packed.size != (count + 1) // 2:
        raise ValueError("Packed INT4 size does not match tensor shape")
    nibbles = np.empty(packed.size * 2, dtype=np.int8)
    nibbles[::2] = packed & 15
    nibbles[1::2] = packed >> 4
    signed = np.where(nibbles >= 8, nibbles - 16, nibbles).astype(np.int8)
    return signed[:count].reshape(shape)


def activation_parameters(low, high):
    low = min(float(low), 0.0)
    high = max(float(high), 0.0)
    scale = (high - low) / 15.0 if high > low else 1.0
    scale = float(np.float32(scale))
    zero = int(np.clip(np.rint(-8.0 - low / scale), -8, 7))
    return {"scale": scale, "zero_point": zero, "min": low, "max": high}


def quantize_activation(x, parameters):
    scale = np.float32(parameters["scale"])
    zero = parameters["zero_point"]
    if not np.isfinite(scale) or scale <= 0 or not -8 <= zero <= 7:
        raise ValueError("Invalid activation quantization parameters")
    return np.clip(np.rint(np.asarray(x, dtype=np.float32) / scale) + zero,
                   -8, 7).astype(np.int8)


class RangeCollector:
    """Observe all extrema and deterministic spatial samples from training data."""
    def __init__(self):
        self.low = np.inf
        self.high = -np.inf
        self.samples = []

    def observe(self, value):
        self.low = min(self.low, float(value.min()))
        self.high = max(self.high, float(value.max()))
        flat = value.reshape(value.shape[0], -1)
        indices = np.linspace(0, flat.shape[1] - 1, min(256, flat.shape[1]), dtype=int)
        self.samples.append(flat[:, indices].reshape(-1).copy())

    def finish(self, method):
        samples = np.concatenate(self.samples).astype(np.float32)
        low, high = min(self.low, 0.0), max(self.high, 0.0)
        best = None
        ratios = [1.0] if method == "minmax" else np.linspace(0.2, 1.0, 41)
        for ratio in ratios:
            parameters = activation_parameters(low * ratio, high * ratio)
            q = quantize_activation(samples, parameters)
            restored = (q.astype(np.float32) - parameters["zero_point"]) * parameters["scale"]
            error = float(np.mean(np.square(restored - samples), dtype=np.float64))
            if best is None or error < best[0]:
                best = (error, parameters, float(ratio))
        result = best[1]
        result.update(observed_min=float(self.low), observed_max=float(self.high),
                      clipping_ratio=best[2], reconstruction_mse=best[0], method=method,
                      sampled_values=int(samples.size))
        return result


def im2col(x, kernel, strides, pads):
    top, left, bottom, right = pads
    x = np.pad(x, ((0, 0), (0, 0), (top, bottom), (left, right)))
    windows = np.lib.stride_tricks.sliding_window_view(x, kernel, axis=(2, 3))
    windows = windows[:, :, ::strides[0], ::strides[1], :, :]
    batch, channels, height, width, kh, kw = windows.shape
    matrix = np.ascontiguousarray(windows.transpose(0, 2, 3, 1, 4, 5))
    return matrix.reshape(batch * height * width, channels * kh * kw), (batch, height, width)


class ResNet8:
    def __init__(self, model_path):
        self.path = Path(model_path)
        self.sha256 = hashlib.sha256(self.path.read_bytes()).hexdigest()
        if self.sha256 != MODEL_SHA256:
            raise ValueError("This interpreter requires the pinned official ResNet-8 model")
        self.model = onnx.load(self.path)
        self.constants = {}
        for initializer in self.model.graph.initializer:
            value = numpy_helper.to_array(initializer).copy()
            self.constants[initializer.name] = value.astype(np.float32) if value.dtype.kind == "f" else value
        self.nodes = []
        self.weights = {}
        self.activation = {}
        self.bias_correction = {}
        for index, node in enumerate(self.model.graph.node):
            attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
            if node.op_type not in ("Conv", "Gemm", "BatchNormalization", "Relu", "Add", "AveragePool", "Reshape", "Softmax"):
                raise ValueError(f"Unsupported operator {node.op_type}")
            if node.op_type == "Conv":
                allowed = {"kernel_shape", "strides", "pads", "dilations", "group", "auto_pad"}
                if (set(attrs) - allowed or attrs.get("group", 1) != 1 or
                        attrs.get("dilations", [1, 1]) != [1, 1] or attrs.get("auto_pad", b"NOTSET") != b"NOTSET"):
                    raise ValueError(f"Unsupported Conv attributes {attrs}")
                weight = self.constants[node.input[1]]
                matrix = weight.reshape(weight.shape[0], -1)
                self._quantize_weights(index, matrix)
            elif node.op_type == "Gemm":
                if (set(attrs) - {"alpha", "beta", "transA", "transB"} or attrs.get("alpha", 1) != 1 or
                        attrs.get("beta", 1) != 1 or attrs.get("transA", 0) != 0):
                    raise ValueError(f"Unsupported Gemm attributes {attrs}")
                weight = self.constants[node.input[1]]
                matrix = weight if attrs.get("transB", 0) else weight.T
                self._quantize_weights(index, matrix)
            elif node.op_type == "BatchNormalization":
                if set(attrs) - {"epsilon", "momentum", "training_mode"} or attrs.get("training_mode", 0):
                    raise ValueError(f"Unsupported BN attributes {attrs}")
            elif node.op_type == "AveragePool":
                if (set(attrs) - {"kernel_shape", "strides", "pads", "ceil_mode", "count_include_pad", "auto_pad"} or
                        any(attrs.get("pads", [0, 0, 0, 0])) or attrs.get("ceil_mode", 0) or
                        attrs.get("auto_pad", b"NOTSET") != b"NOTSET"):
                    raise ValueError(f"Unsupported pooling attributes {attrs}")
            self.nodes.append((node, attrs))
        if tuple(self.weights) != MAC_NODES:
            raise ValueError("Expected exactly nine Conv nodes and one Gemm")

    def _quantize_weights(self, index, matrix):
        scale = np.maximum(np.max(np.abs(matrix), axis=1) / 7.0, np.finfo(np.float32).tiny).astype(np.float32)
        quantized = np.clip(np.rint(matrix / scale[:, None]), -7, 7).astype(np.int8)
        packed = pack_int4(quantized)
        restored = unpack_int4(packed, quantized.shape)
        if not np.array_equal(quantized, restored):
            raise ValueError("Weight nibble roundtrip failed")
        bound = int(matrix.shape[1]) * 15 * 7
        if bound >= np.iinfo(np.int32).max:
            raise ValueError("Potential int32 dot-product overflow")
        self.weights[index] = {"packed": packed, "shape": list(matrix.shape), "scale": scale,
                               "q": restored.astype(np.int32), "float": np.ascontiguousarray(matrix),
                               "accumulator_abs_bound": bound}

    def _activation_codes(self, index, x, parameters):
        codes = quantize_activation(x, parameters)
        return unpack_int4(pack_int4(codes), codes.shape)

    def _integer_dot(self, index, matrix, kernel):
        return matrix @ kernel.T

    def forward(self, image, quantized=False, observers=None, capture=None, stop_at=None,
                quantized_mac=None):
        tensors = dict(self.constants)
        tensors[self.model.graph.input[0].name] = np.asarray(image, dtype=np.float32)
        for index, (node, attrs) in enumerate(self.nodes):
            args = [tensors[name] for name in node.input]
            x = args[0]
            op = node.op_type
            if index in self.weights:
                if observers is not None:
                    observers[index].observe(x)
                weight = self.weights[index]
                if quantized:
                    params = self.activation[str(index)]
                    codes = self._activation_codes(index, x, params)
                    x = codes.astype(np.int32) - params["zero_point"]
                if op == "Conv":
                    matrix, (batch, height, width) = im2col(x, tuple(args[1].shape[2:]),
                                                          attrs.get("strides", [1, 1]),
                                                          attrs.get("pads", [0, 0, 0, 0]))
                else:
                    matrix = x
                kernel = weight["q"] if quantized else weight["float"]
                if quantized and quantized_mac is not None:
                    accum = quantized_mac(index, matrix, kernel, params["zero_point"])
                elif quantized:
                    accum = self._integer_dot(index, matrix, kernel)
                else:
                    accum = matrix @ kernel.T
                if quantized:
                    if accum.dtype != np.int32:
                        raise TypeError("Quantized MAC must accumulate in int32")
                    result = accum.astype(np.float32) * (weight["scale"] * np.float32(params["scale"]))
                else:
                    result = accum
                if len(args) > 2:
                    result = result + args[2]
                if quantized and index in self.bias_correction:
                    result = result + self.bias_correction[index]
                if op == "Conv":
                    result = result.reshape(batch, height, width, -1).transpose(0, 3, 1, 2)
            elif op == "BatchNormalization":
                scale, bias, mean, variance = [v.reshape(1, -1, 1, 1) for v in args[1:]]
                result = scale * (x - mean) / np.sqrt(variance + np.float32(attrs.get("epsilon", 1e-5))) + bias
            elif op == "Relu":
                result = np.maximum(x, 0)
            elif op == "Add":
                result = x + args[1]
            elif op == "AveragePool":
                kh, kw = attrs["kernel_shape"]
                sh, sw = attrs.get("strides", [1, 1])
                windows = np.lib.stride_tricks.sliding_window_view(x, (kh, kw), axis=(2, 3))
                result = windows[:, :, ::sh, ::sw].mean(axis=(-2, -1), dtype=np.float32)
            elif op == "Reshape":
                if list(args[1]) != [1, 64] or x.shape[1:] != (64, 1, 1):
                    raise ValueError("Unexpected reshape in pinned model")
                result = x.reshape(x.shape[0], 64)
            elif op == "Softmax":
                axis = attrs.get("axis", -1)
                exponent = np.exp(x - x.max(axis=axis, keepdims=True))
                result = exponent / exponent.sum(axis=axis, keepdims=True)
            if not np.isfinite(result).all():
                raise ValueError(f"Nonfinite values at node {index}")
            tensors[node.output[0]] = result.astype(np.float32, copy=False)
            if capture is not None:
                capture[index] = tensors[node.output[0]].copy()
            if index == stop_at:
                return tensors[node.output[0]]
        return tensors[self.model.graph.output[0].name]

    def export(self, directory, calibration):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        arrays = {}
        layers = []
        for index, weight in self.weights.items():
            key = f"node_{index}"
            arrays[key + "_packed"] = weight["packed"]
            arrays[key + "_scale"] = weight["scale"]
            if index in self.bias_correction:
                arrays[key + "_bias_correction"] = self.bias_correction[index]
            node = self.nodes[index][0]
            layers.append({"node": index, "name": node.name, "op": node.op_type,
                           "weight_shape_MK": weight["shape"], "packed_key": key + "_packed",
                           "scale_key": key + "_scale", "bias": self.constants[node.input[2]].tolist(),
                           "accumulator_abs_bound": weight["accumulator_abs_bound"],
                           "activation": self.activation[str(index)]})
        np.savez(directory / "weights_int4.npz", **arrays)
        payload = {"model_sha256": self.sha256, "quantization": "W4A4",
                   "weight_codes": [-7, 7], "activation_codes": [-8, 7],
                   "weight_scale": "per output channel", "activation_scale": "static per tensor affine",
                   "rounding": "nearest ties to even", "packing": "signed two's complement; even element low nibble",
                   "accumulation": "int32", "other_operations": "FP32 bias/rescale/BN/Add/ReLU/pool/softmax",
                   "calibration": calibration, "layers": layers}
        (directory / "calibration.json").write_text(json.dumps(payload, indent=2) + "\n")
        return payload

    def load_quantization(self, directory):
        directory = Path(directory)
        metadata = json.loads((directory / "calibration.json").read_text())
        if metadata["model_sha256"] != self.sha256:
            raise ValueError("Calibration belongs to a different ONNX model")
        if [layer["node"] for layer in metadata["layers"]] != list(MAC_NODES):
            raise ValueError("Incomplete quantization manifest")
        self.bias_correction = {}
        self.activation = {}
        with np.load(directory / "weights_int4.npz") as arrays:
            for layer in metadata["layers"]:
                index = layer["node"]
                shape = layer["weight_shape_MK"]
                self.weights[index]["packed"] = arrays[layer["packed_key"]].copy()
                self.weights[index]["q"] = unpack_int4(self.weights[index]["packed"], shape).astype(np.int32)
                self.weights[index]["scale"] = arrays[layer["scale_key"]].copy()
                self.activation[str(index)] = layer["activation"]
                correction_key = f"node_{index}_bias_correction"
                if correction_key in arrays:
                    self.bias_correction[index] = arrays[correction_key].copy()
        return metadata
