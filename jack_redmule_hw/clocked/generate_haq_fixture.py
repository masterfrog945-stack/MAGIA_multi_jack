"""Generate a MAGIA firmware fixture for a layer-wise W4A4/W8A8 (HAQ) policy.

The numerical model is resnet8_redmule/haq/quant.py with the frozen
calibration bank used during the policy search. Each Conv/Gemm node runs on
the mixed RedMulE in its own integer mode. Because the datapath returns signed
INT16 partial sums, the emitter splits K into word chunks and, if needed, splits
activations into bit planes so that every launch is bounded for any input.

--policy all16 is the FP16 baseline on the same firmware: every Conv/Gemm on
RedMulE's FP16 mode, numerical model fp16_model.py.
"""

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "resnet8_redmule/haq"))
import blas_threads  # noqa: E402,F401  (pins BLAS threads before NumPy loads)
import numpy as np  # noqa: E402
from generate_resnet8_fixture import activation_cutoffs, emit_graph, pack_weights, put_array
from quant import MAC_NODES, QuantEvaluator, normalize_policy

INT16 = (-32768, 32767)
# Scratch starts at L1 + 0x20000; the tile L1 window ends at L1 + 0xDFFFF.
SCRATCH_BYTES = 0xDFFFF - 0x20000
BLOCK = 64  # Output positions per block in haq_mac.h


def parse_policy(text):
    path = Path(text)
    if path.suffix == ".json" and path.exists():
        data = json.loads(path.read_text(encoding="utf8"))
        if data.get("nodes") != list(MAC_NODES):
            raise ValueError("Policy file does not describe the pinned MAC nodes")
        policy = data["policy"]
    elif text in ("all4", "all8"):
        policy = [int(text[-1])] * len(MAC_NODES)
    elif len(text) == len(MAC_NODES) and set(text) <= {"4", "8"}:
        policy = [int(c) for c in text]
    else:
        raise ValueError("Use a policy JSON, all4, all8 or ten digits of 4/8 such as 8888888448")
    policy = normalize_policy(policy)
    if any(w != a or w not in (4, 8) for w, a in policy):
        raise ValueError("The mixed RedMulE executes only paired W4A4 and W8A8 jobs")
    return policy


def plan_launches(weights, bits):
    """Choose activation plane width and K word chunks with bounded INT16 sums."""
    rows, depth = weights.shape
    lanes = 16 // bits
    words = (depth + lanes - 1) // lanes
    padded = np.zeros((rows, words * lanes), dtype=np.int64)
    padded[:, :depth] = weights
    grouped = padded.reshape(rows, words, lanes)
    positive = np.maximum(grouped, 0).sum(axis=2)
    negative = np.minimum(grouped, 0).sum(axis=2)
    best = None
    for plane_bits in (p for p in (8, 4, 2, 1) if p <= bits):
        top = (1 << plane_bits) - 1
        ends, high, low = [], np.zeros(rows, np.int64), np.zeros(rows, np.int64)
        feasible = True
        for word in range(words):
            if (positive[:, word] * top > INT16[1]).any() or (negative[:, word] * top < INT16[0]).any():
                feasible = False
                break
            high += positive[:, word]
            low += negative[:, word]
            if (high * top > INT16[1]).any() or (low * top < INT16[0]).any():
                ends.append(word)
                high, low = positive[:, word].copy(), negative[:, word].copy()
        if not feasible:
            continue
        ends.append(words)
        starts = [0] + ends[:-1]
        planes = bits // plane_bits
        padded_words = planes * sum((e - s + 15) // 16 * 16 for s, e in zip(starts, ends))
        key = (planes * len(ends), padded_words, -plane_bits)
        if best is None or key < best[0]:
            best = key, plane_bits, ends
    if best is None:
        raise ValueError("No INT16-safe launch plan")
    return best[1], best[2]


def out_shift_plan(weights, bits):
    """--out-shift (dual-path RedMulE only): one job per block, the whole reduction and the
    full-width activation codes, so the INT32 sum stays inside the engine; the output stage
    returns sat16(floor(acc / 2^s + 1/2)). s is the smallest shift with which that cannot
    saturate for any input: the bound uses the positive and the negative weights of each
    row times the largest activation code."""
    rows, depth = weights.shape
    lanes = 16 // bits
    words = (depth + lanes - 1) // lanes
    top = (1 << bits) - 1
    w = np.asarray(weights, dtype=np.int64)
    high = int(np.maximum(w, 0).sum(axis=1).max()) * top
    low = int(np.minimum(w, 0).sum(axis=1).min()) * top
    shift = 0
    while (high + ((1 << shift) >> 1)) >> shift > INT16[1] or (low + ((1 << shift) >> 1)) >> shift < INT16[0]:
        shift += 1
    return bits, [words], shift


def apply_out_shift(acc, shift):
    """The dual-path output stage, then the core's scaling back: (sat16(floor(acc/2^s + 1/2))) * 2^s."""
    if shift == 0:
        return acc
    q = (np.asarray(acc, dtype=np.int64) + (1 << (shift - 1))) >> shift   # >> is floor in NumPy
    return (np.clip(q, *INT16) << shift).astype(np.int32)


def shifted_forward(model, shifts):
    """emit_graph forward hook: the quantized pass with every MAC sum rounded like the
    dual-path output stage; hashes as record_mac (wide) in generate_resnet8_fixture.py."""
    def forward(image, capture, mac_results):
        def mac(index, inputs, weights, zero_point):
            result = apply_out_shift(inputs @ weights.T, shifts[index])
            hashes = []
            for tiles in (1, 4):
                for tile in range(tiles):
                    digest = np.full(weights.shape[0], 2166136261, dtype=np.uint32)
                    for pixel in result[tile * len(result) // tiles:(tile + 1) * len(result) // tiles]:
                        digest = (digest ^ pixel.astype(np.uint32)) * np.uint32(16777619)
                    hashes.append(digest)
            mac_results[index] = np.array(hashes)
            return result
        return model.forward(image, quantized=True, capture=capture, quantized_mac=mac)
    return forward


def check_scratch(depth, padded_rows, ends, channels, output_hw, kernel_hw, stride_hw):
    """Largest scratch use of haq_mac.h for one tile (1 or 4 tiles per layer)."""
    largest = max(e - s for s, e in zip([0] + ends[:-1], ends))
    k = (largest + 15) // 16 * 16
    cells = BLOCK * padded_rows
    (oh, ow), (kh, kw), (sh, sw) = output_hw, kernel_hw, stride_hw
    width = (ow - 1) * sw + kw
    rows = max((e - 1) * sh + kh - s * sh
               for harts in (1, 4) for h in range(harts)
               for s, e in [(h * oh // harts, (h + 1) * oh // harts)] if e > s)
    code_plane = (channels * rows * width + 3) // 4 * 4
    cutoffs = 256 * 4
    used = (cells * 4 + code_plane + depth * 4 + BLOCK * 4 + cutoffs
            + padded_rows * k * 2 + k * BLOCK * 2 + cells * 2)
    if used > SCRATCH_BYTES:
        raise ValueError(f"Scratch layout needs {used} bytes, limit {SCRATCH_BYTES}")
    return used


def haq_mac(stream, index, op, attrs, source_shape, output_shape, model, node, actual):
    bits = model.modes[index][0]
    metadata = model.activation[str(index)]
    if metadata["zero_point"] != -(1 << (bits - 1)):
        raise ValueError(f"Node {index} needs an unsigned activation range")
    weights = model.weights[index]["q"]
    if np.abs(weights).max() >= 1 << (bits - 1):
        raise ValueError(f"Node {index} weight exceeds signed INT{bits}")
    input_channels, input_height, input_width = source_shape[1:] if op == "Conv" else (source_shape[1], 1, 1)
    output_channels, output_height, output_width = output_shape[1:] if op == "Conv" else (output_shape[1], 1, 1)
    if output_channels > 64:
        raise ValueError("haq_mac.h keeps 64 per-channel hashes")
    kernel_height, kernel_width = attrs.get("kernel_shape", [1, 1])
    stride_height, stride_width = attrs.get("strides", [1, 1])
    pad_top, pad_left, _, _ = attrs.get("pads", [0, 0, 0, 0])
    packed = pack_weights(weights, bits)
    if OUT_SHIFTS:
        plane_bits, ends, out_shift = out_shift_plan(weights, bits)
        assert out_shift == OUT_SHIFTS[index]
    else:
        plane_bits, ends = plan_launches(weights, bits)
        out_shift = None
    scratch = check_scratch(weights.shape[1], packed.shape[0], ends, input_channels,
                            (output_height, output_width), (kernel_height, kernel_width),
                            (stride_height, stride_width))
    scale = np.float32(metadata["scale"])
    put_array(stream, "uint32_t", f"threshold_{index}", activation_cutoffs(scale, bits))
    put_array(stream, "uint16_t", f"weights_{index}", packed)
    put_array(stream, "float", f"scale_{index}", model.weights[index]["scale"] * scale)
    put_array(stream, "float", f"bias_{index}", model.constants[node.input[2]])
    put_array(stream, "float", f"correction_{index}", model.bias_correction[index])
    put_array(stream, "uint32_t", f"expected_accum_{index}", actual)
    put_array(stream, "uint16_t", f"ends_{index}", ends)
    dimensions = [index, input_channels, input_height, input_width, output_channels,
                  output_height, output_width, kernel_height, kernel_width, stride_height,
                  stride_width, pad_top, pad_left, *packed.shape]
    prefix = ", ".join(str(value) for value in dimensions)
    shift_text = "" if out_shift is None else f", output shift {out_shift}"
    shift_field = "" if out_shift is None else f", {out_shift}"
    print(f"/* node {index}: W{bits}A{bits}, {bits // plane_bits} plane(s) x {len(ends)} chunk(s)"
          f"{shift_text}, scratch {scratch} B */", file=stream)
    print(f"static const mac_layer_t mac_{index} = {{\n    {prefix}, threshold_{index},\n"
          f"    weights_{index}, scale_{index}, bias_{index}, correction_{index}, expected_accum_{index},\n"
          f"    {bits}, {plane_bits}, {len(ends)}, ends_{index}{shift_field}\n}};", file=stream)
    LAUNCH_PLAN[index] = {"bits": bits, "plane_bits": plane_bits, "chunks": len(ends),
                          "launches_per_block": bits // plane_bits * len(ends), "scratch_bytes": scratch}
    if out_shift is not None:
        LAUNCH_PLAN[index]["out_shift"] = out_shift


def check_scratch_fp16(depth, padded_rows, k, channels, output_hw, kernel_hw, stride_hw):
    """Largest scratch use of mac_part_fp16 in haq_mac.h for one tile (1 or 4 tiles per layer)."""
    (oh, ow), (kh, kw), (sh, sw) = output_hw, kernel_hw, stride_hw
    width = (ow - 1) * sw + kw
    rows = max((e - 1) * sh + kh - s * sh
               for harts in (1, 4) for h in range(harts)
               for s, e in [(h * oh // harts, (h + 1) * oh // harts)] if e > s)
    plane = (channels * rows * width + 15) // 16 * 16 * 2
    used = plane + depth * 4 + BLOCK * 4 + padded_rows * k * 2 + k * BLOCK * 2 + padded_rows * BLOCK * 2
    if used > SCRATCH_BYTES:
        raise ValueError(f"FP16 scratch layout needs {used} bytes, limit {SCRATCH_BYTES}")
    return used


def fp16_mac(stream, index, op, attrs, source_shape, output_shape, model, node, actual):
    kernel = model.kernel16[index]
    rows, depth = kernel.shape
    padded_rows, k = (rows + 7) & ~7, (depth + 15) // 16 * 16
    weights = np.zeros((padded_rows, k), dtype=np.float16)
    weights[:rows, :depth] = kernel
    input_channels, input_height, input_width = source_shape[1:] if op == "Conv" else (source_shape[1], 1, 1)
    output_channels, output_height, output_width = output_shape[1:] if op == "Conv" else (output_shape[1], 1, 1)
    if output_channels > 64:
        raise ValueError("haq_mac.h keeps 64 per-channel hashes")
    kernel_height, kernel_width = attrs.get("kernel_shape", [1, 1])
    stride_height, stride_width = attrs.get("strides", [1, 1])
    pad_top, pad_left, _, _ = attrs.get("pads", [0, 0, 0, 0])
    scratch = check_scratch_fp16(depth, padded_rows, k, input_channels,
                                 (output_height, output_width), (kernel_height, kernel_width),
                                 (stride_height, stride_width))
    put_array(stream, "uint16_t", f"weights_{index}", weights.view(np.uint16))
    put_array(stream, "float", f"bias_{index}", model.constants[node.input[2]])
    put_array(stream, "uint32_t", f"expected_accum_{index}", actual)
    dimensions = [index, input_channels, input_height, input_width, output_channels,
                  output_height, output_width, kernel_height, kernel_width, stride_height,
                  stride_width, pad_top, pad_left, padded_rows, k]
    prefix = ", ".join(str(value) for value in dimensions)
    print(f"/* node {index}: FP16, K {depth} padded to {k}, scratch {scratch} B */", file=stream)
    print(f"static const mac_layer_t mac_{index} = {{\n    {prefix}, 0,\n"
          f"    weights_{index}, 0, bias_{index}, 0, expected_accum_{index},\n"
          f"    16, 16, 1, 0\n}};", file=stream)
    LAUNCH_PLAN[index] = {"bits": 16, "plane_bits": 16, "chunks": 1,
                          "launches_per_block": 1, "scratch_bytes": scratch}


LAUNCH_PLAN = {}
OUT_SHIFTS = {}   # --out-shift: node -> output shift of the dual-path output stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--policy", required=True,
                        help="policy JSON, all4, all8, all16 (FP16), or e.g. 8888888448")
    parser.add_argument("--sample", default="0", help="CIFAR-10 test index or 'official'")
    parser.add_argument("--out-shift", action="store_true",
                        help="dual-path RedMulE: one job per block with the output-stage shift "
                             "(firmware built with HAQ_OUTSHIFT); changes the arithmetic")
    args = parser.parse_args()
    if args.out_shift and args.policy == "all16":
        parser.error("--out-shift applies to the integer policies only")
    if args.policy == "all16":
        from fp16_model import FP16ResNet8
        model = FP16ResNet8()
        text, emitter, forward = "all16", fp16_mac, model.forward_fp16
        description = "all-FP16 policy (RedMulE FP16 mode, FP32 elsewhere)"
    else:
        policy = parse_policy(args.policy)
        evaluator = QuantEvaluator()
        model = evaluator.model_for(policy)
        text, emitter, forward = "".join(str(w) for w, _ in policy), haq_mac, None
        description = f"HAQ policy {text} (frozen calibration bank)"
        if args.out_shift:
            OUT_SHIFTS.update({i: out_shift_plan(model.weights[i]["q"], model.modes[i][0])[2]
                               for i in MAC_NODES})
            forward = shifted_forward(model, OUT_SHIFTS)
            description += ", dual-path output shift, one job per block"
    sys.path.insert(0, str(ROOT / "jack_redmule_hw/model"))
    from run_resnet8_int4 import MODEL, load_test_images
    if args.sample == "official":
        with np.load(MODEL.with_name("inputs.npz")) as values:
            image = values[values.files[0]].reshape(1, 3, 32, 32).astype(np.float32)
        sample_index, label = -1, -1
    else:
        sample_index = int(args.sample)
        if not 0 <= sample_index < 10_000:
            parser.error("CIFAR-10 test index must be between 0 and 9999")
        row = load_test_images()[sample_index]
        image, label = row[1:].reshape(1, 3, 32, 32).astype(np.float32), int(row[0])
    scores = emit_graph(args.output, model, image, sample_index, label, emitter,
                        description, wide_hash=True, forward=forward)
    summary = {"policy": text, "sample": sample_index, "label": label,
               "out_shift": bool(args.out_shift),
               "predicted": int(np.argmax(scores)), "scores": [float(s) for s in scores],
               "launch_plan": {str(k): v for k, v in LAUNCH_PLAN.items()}}
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(json.dumps({k: summary[k] for k in ("policy", "sample", "label", "predicted")}))


if __name__ == "__main__":
    main()
