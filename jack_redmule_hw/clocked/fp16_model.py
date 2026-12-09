"""Bit-exact model of the all-FP16 ResNet-8 firmware on RedMulE (integer_mode 0).

RedMulE's FP16 mode passes each output's running sum along a row of FP16 FMAs and
feeds it back for the next eight reduction elements. Every output is therefore a
chain acc = fma(x[k], w[k], acc) over k = 0 .. K-1, starting from Y = +0 and rounded
to FP16 (round to nearest even) once per step. The firmware pads K to a multiple of
16 with +0 operands, which only turns a -0 sum into +0.

The product of two FP16 values is exact in binary64. Adding it to an FP16 running sum
in binary64 is either exact or loses only bits far below FP16's rounding position, so
rounding that binary64 sum to FP16 (NumPy's astype, a single correct rounding) gives
the FMA result.

Outside the MAC nodes the firmware computes in FP32 exactly like
resnet8_redmule/int4/reference.py: the FP32 MAC input is rounded to FP16 on the core,
and the FP16 result is widened to FP32 before the bias is added.

Usage:
  python fp16_model.py selftest            # expected HAQ_SWEEP16 hashes
  python fp16_model.py evaluate OUT.json   # Top-1 on the 10,000 CIFAR-10 test images
"""

import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "resnet8_redmule/haq"))
sys.path.insert(0, str(ROOT / "jack_redmule_hw/model"))
import blas_threads  # noqa: E402,F401  (pins BLAS threads before NumPy loads)
import numpy as np  # noqa: E402
from quant import MAC_NODES, MODEL, ResNet8  # noqa: E402
from reference import im2col  # noqa: E402

FNV_OFFSET, FNV_PRIME = np.uint32(2166136261), np.uint32(16777619)
# Shapes (m, k, n) of the firmware's FP16 self-test, in its order.
SWEEP_SHAPES = [(16, 32, 64), (16, 144, 64), (32, 16, 64), (32, 144, 64), (32, 288, 64),
                (64, 32, 16), (64, 288, 16), (64, 576, 16), (16, 64, 16)]


def padded_k(depth):
    return (depth + 15) // 16 * 16


def fp16_chain(x, w, k=None):
    """RedMulE FP16 GEMM: x (P, D) float16, w (O, D) float16 -> (P, O) float16."""
    if x.dtype != np.float16 or w.dtype != np.float16:
        raise TypeError("fp16_chain expects float16 operands")
    xt = np.ascontiguousarray(x.T)
    wt = np.ascontiguousarray(w.T).astype(np.float64)
    acc = np.zeros((x.shape[0], w.shape[0]), dtype=np.float16)
    for d in range(x.shape[1]):
        acc = (acc.astype(np.float64) + xt[d].astype(np.float64)[:, None] * wt[d][None, :]
               ).astype(np.float16)
    if k is not None and k > x.shape[1]:
        acc = (acc.astype(np.float64) + 0.0).astype(np.float16)
    return acc


def fnv(digest, values):
    return (digest ^ values.astype(np.uint32)) * FNV_PRIME


def tile_hashes(z):
    """Per-channel FNV-1a of the FP16 result bits, for 1 tile then each of 4 tiles."""
    bits = z.view(np.uint16)
    hashes = []
    for tiles in (1, 4):
        for tile in range(tiles):
            digest = np.full(z.shape[1], FNV_OFFSET, dtype=np.uint32)
            for pixel in bits[tile * len(bits) // tiles:(tile + 1) * len(bits) // tiles]:
                digest = fnv(digest, pixel)
            hashes.append(digest)
    return np.array(hashes)


class FP16ResNet8(ResNet8):
    """The pinned ResNet-8 with every Conv/Gemm on RedMulE's FP16 mode."""

    def __init__(self, model_path=MODEL):
        super().__init__(model_path)
        self.kernel16 = {}
        for index, weight in self.weights.items():
            kernel = weight["float"]
            half = kernel.astype(np.float16)
            if not np.array_equal(half.astype(np.float32), kernel):
                raise ValueError(f"Node {index} weights are not FP16 values")
            self.kernel16[index] = half

    def forward_fp16(self, image, capture=None, mac_hashes=None):
        tensors = dict(self.constants)
        tensors[self.model.graph.input[0].name] = np.asarray(image, dtype=np.float32)
        for index, (node, attrs) in enumerate(self.nodes):
            args = [tensors[name] for name in node.input]
            x = args[0]
            op = node.op_type
            if index in self.weights:
                x16 = x.astype(np.float16)
                if op == "Conv":
                    matrix, (batch, height, width) = im2col(x16, tuple(args[1].shape[2:]),
                                                          attrs.get("strides", [1, 1]),
                                                          attrs.get("pads", [0, 0, 0, 0]))
                else:
                    matrix = x16
                z = fp16_chain(matrix, self.kernel16[index], padded_k(matrix.shape[1]))
                if mac_hashes is not None:
                    mac_hashes[index] = tile_hashes(z)
                result = z.astype(np.float32)
                if len(args) > 2:
                    result = result + args[2]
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
            else:
                raise ValueError(f"Unsupported operation {op}")
            if not np.isfinite(result).all():
                raise ValueError(f"Nonfinite values at node {index}")
            tensors[node.output[0]] = result.astype(np.float32, copy=False)
            if capture is not None:
                capture[index] = tensors[node.output[0]].copy()
        return tensors[self.model.graph.output[0].name]


def sweep_values(state, count):
    """The firmware's sweep_half(): LCG words mapped to FP16 values of 2^-5 .. 2^3."""
    out = np.empty(count, dtype=np.uint16)
    for i in range(count):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        out[i] = ((state >> 16) & 0x8000) | ((10 + ((state >> 24) & 7)) << 10) | ((state >> 8) & 0x3FF)
    return state, out


def selftest():
    state, lines = 2026, []
    for m, k, n in SWEEP_SHAPES:
        state, w = sweep_values(state, m * k)
        state, a = sweep_values(state, k * n)
        x16 = a.view(np.float16).reshape(k, n).T          # positions x reduction
        w16 = w.view(np.float16).reshape(m, k)
        z = fp16_chain(np.ascontiguousarray(x16), w16, k).T  # (m, n), row-major like c[]
        bits = np.ascontiguousarray(z).view(np.uint16).ravel()
        digest = int(FNV_OFFSET)
        for value in bits:
            digest = (digest ^ int(value)) * int(FNV_PRIME) & 0xFFFFFFFF
        lines.append(f"HAQ_SWEEP16 m={m} k={k} n={n} hash={digest:x} c0={bits[0]:x} c1={bits[1]:x}")
    return lines


def evaluate(output):
    from run_resnet8_int4 import load_test_images
    rows = load_test_images()
    model = FP16ResNet8()
    images = rows[:, 1:].reshape(-1, 3, 32, 32).astype(np.float32)
    labels = rows[:, 0].astype(np.int64)
    start, scores = time.time(), []
    for first in range(0, len(images), 250):
        scores.append(model.forward_fp16(images[first:first + 250]))
        print(f"{first + 250} images, {time.time() - start:.0f} s", flush=True)
    scores = np.concatenate(scores)
    predicted = scores.argmax(axis=1)
    result = {"policy": "all16", "description": "all ten MAC nodes on RedMulE FP16 mode "
              "(FP16 operands, FP16 chain accumulation), FP32 elsewhere, as the firmware",
              "images": int(len(labels)), "correct": int((predicted == labels).sum()),
              "top1": float((predicted == labels).mean()),
              "scores_sha256": __import__("hashlib").sha256(scores.tobytes()).hexdigest()}
    Path(output).write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    np.savez_compressed(Path(output).with_suffix(".npz"), scores=scores, labels=labels)
    print(json.dumps(result))


if __name__ == "__main__":
    if sys.argv[1:2] == ["selftest"]:
        print("\n".join(selftest()))
    elif sys.argv[1:2] == ["evaluate"] and len(sys.argv) == 3:
        evaluate(sys.argv[2])
    else:
        raise SystemExit(__doc__)
