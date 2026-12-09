"""Generate a MAGIA firmware fixture from the pinned W4A4 ResNet-8 checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
from run_resnet8_int4 import MODEL, REFERENCE, ResNet8, load_test_images


def put_array(stream, ctype, name, values):
    values = np.asarray(values).ravel()
    convert = (lambda value: float(value).hex() + "f") if ctype == "float" else int
    print(f"static const {ctype} {name}[{values.size}] = {{", file=stream)
    for start in range(0, values.size, 12):
        print("    " + ", ".join(str(convert(x)) for x in values[start:start + 12]) + ",", file=stream)
    print("};", file=stream)


def pack_weights(weights, bits=4):
    rows, width = weights.shape
    lanes = 16 // bits
    padded_rows = (rows + 7) & ~7
    block = lanes * 16
    padded_width = ((width + block - 1) // block) * block
    codes = np.zeros((padded_rows, padded_width), dtype=np.uint16)
    codes[:rows, :width] = weights & ((1 << bits) - 1)
    words = codes[:, 0::lanes].copy()
    for lane in range(1, lanes):
        words |= codes[:, lane::lanes] << (bits * lane)
    return words


def activation_cutoffs(scale, bits=4):
    """Find the first binary32 input code yielding each nonzero bin."""
    cutoffs = []
    for level in range(1, 1 << bits):
        low, high = 0, 0x7f7fffff  # Nonnegative finite IEEE-754 bit order.
        while low < high:
            midpoint = (low + high) // 2
            value = np.uint32(midpoint).view(np.float32)
            with np.errstate(over="ignore"):
                if np.rint(value / scale) < level:
                    low = midpoint + 1
                else:
                    high = midpoint
        cutoffs.append(low)
    return cutoffs


def mac_fixture(stream, index, op, attrs, source_shape, output_shape, model, node, actual):
    metadata = model.activation[str(index)]
    if metadata["zero_point"] != -8:
        raise ValueError(f"Node {index} needs a different signedness or zero-point correction")
    weights = model.weights[index]["q"]
    lower = np.minimum(weights, 0).sum(axis=1) * 15
    upper = np.maximum(weights, 0).sum(axis=1) * 15
    if lower.min() < -32768 or upper.max() > 32767:
        raise ValueError(f"Node {index} may exceed signed INT16 transport")
    input_channels, input_height, input_width = source_shape[1:] if op == "Conv" else (source_shape[1], 1, 1)
    output_channels, output_height, output_width = output_shape[1:] if op == "Conv" else (output_shape[1], 1, 1)
    kernel_height, kernel_width = attrs.get("kernel_shape", [1, 1])
    stride_height, stride_width = attrs.get("strides", [1, 1])
    padding = attrs.get("pads", [0, 0, 0, 0])
    pad_top, pad_left, _, _ = padding
    if (any(pad not in (0, 1) for pad in padding) or
            (output_height - 1) * stride_height + kernel_height > input_height + 2 or
            (output_width - 1) * stride_width + kernel_width > input_width + 2):
        raise ValueError(f"Node {index} exceeds the firmware's spatial padding capacity")
    packed = pack_weights(weights)
    scale = np.float32(metadata["scale"])
    put_array(stream, "uint32_t", f"threshold_{index}", activation_cutoffs(scale))
    put_array(stream, "uint16_t", f"weights_{index}", packed)
    put_array(stream, "float", f"scale_{index}", model.weights[index]["scale"] * scale)
    put_array(stream, "float", f"bias_{index}", model.constants[node.input[2]])
    put_array(stream, "float", f"correction_{index}", model.bias_correction[index])
    put_array(stream, "uint32_t", f"expected_accum_{index}", actual)
    dimensions = [index, input_channels, input_height, input_width, output_channels,
                  output_height, output_width, kernel_height, kernel_width, stride_height,
                  stride_width, pad_top, pad_left, *packed.shape]
    prefix = ", ".join(str(value) for value in dimensions)
    print(f"static const mac_layer_t mac_{index} = {{\n    {prefix}, threshold_{index},\n"
          f"    weights_{index}, scale_{index}, bias_{index}, correction_{index}, expected_accum_{index}\n}};", file=stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sample", default="0", help="CIFAR-10 test index or 'official'")
    args = parser.parse_args()
    config = json.loads((REFERENCE / "CURRENT_W4A4.json").read_text(encoding="utf-8"))
    artifact = REFERENCE / config["artifact_directory"]
    for name, key in (("weights_int4.npz", "weight_sha256"), ("calibration.json", "calibration_sha256")):
        if hashlib.sha256((artifact / name).read_bytes()).hexdigest() != config[key]:
            raise ValueError(f"Mismatched checkpoint file {name}")
    model = ResNet8(MODEL)
    model.load_quantization(artifact)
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

    emit_graph(args.output, model, image, sample_index, label, mac_fixture,
               "verified W4A4 checkpoint", expected_scores=(
                   np.load(REFERENCE / config["results_directory"] / "outputs.npz")["scores"][sample_index]
                   if sample_index >= 0 else None))


def emit_graph(output, model, image, sample_index, label, emit_mac, description,
               expected_scores=None, wide_hash=False, forward=None):
    """forward(image, capture, mac_results), if given, replaces the quantized forward pass;
    it must fill capture and mac_results like record_mac below."""
    capture, mac_results = {}, {}

    def record_mac(index, inputs, weights, zero_point):
        result = inputs @ weights.T
        hashes = []
        for tiles in (1, 4):
            for tile in range(tiles):
                digest = np.full(weights.shape[0], 2166136261, dtype=np.uint32)
                for pixel in result[tile * len(result) // tiles:(tile + 1) * len(result) // tiles]:
                    values = pixel if wide_hash else pixel.astype(np.uint16)
                    digest = (digest ^ values.astype(np.uint32)) * np.uint32(16777619)
                hashes.append(digest)
        mac_results[index] = np.array(hashes)
        return result

    if forward is None:
        scores = model.forward(image, quantized=True, capture=capture, quantized_mac=record_mac)
    else:
        scores = forward(image, capture, mac_results)
    if expected_scores is not None:
        np.testing.assert_array_equal(scores[0], expected_scores)
    names = {model.model.graph.input[0].name: ("network_input", image.shape)}
    instructions = []
    with output.open("w", encoding="ascii", newline="\n") as stream:
        print(f"/* Generated from {description}. Sample {sample_index}. */", file=stream)
        print(f"enum {{ sample_index = {sample_index}, sample_label = {label} }};", file=stream)
        put_array(stream, "float", "fixture_input", image)
        put_array(stream, "float", "expected_scores", scores)
        print(f"static float network_input[{image.size}];", file=stream)
        for index, (node, attrs) in enumerate(model.nodes):
            op, result = node.op_type, capture[index]
            source, source_shape = names[node.input[0]]
            dest = f"tensor_{index}"
            if op == "Reshape":
                names[node.output[0]] = (source, result.shape)
                continue
            print(f"static float {dest}[{result.size}];", file=stream)
            names[node.output[0]] = (dest, result.shape)
            if op in ("Conv", "Gemm"):
                emit_mac(stream, index, op, attrs, source_shape, result.shape, model, node, mac_results[index])
                instructions.append(f"mac(&mac_{index}, {source}, {dest});")
            elif op == "BatchNormalization":
                for name, tensor in zip(("gamma", "beta", "mean", "variance"), node.input[1:]):
                    value = model.constants[tensor]
                    if name == "variance":
                        value = np.reciprocal(np.sqrt(value + np.float32(attrs.get("epsilon", 1e-5))))
                        name = "inv_denom"
                    put_array(stream, "float", f"{name}_{index}", value)
                channels, height, width = result.shape[1:]
                instructions.append(f"batchnorm({source}, {dest}, {channels}, {height * width}, "
                                    f"gamma_{index}, beta_{index}, mean_{index}, inv_denom_{index});")
            elif op == "Relu":
                instructions.append(f"relu({source}, {dest}, {result.size});")
            elif op == "Add":
                right, _ = names[node.input[1]]
                instructions.append(f"add({source}, {right}, {dest}, {result.size});")
            elif op == "AveragePool":
                if (result.shape[2:] != (1, 1) or source_shape[2:] != (8, 8) or
                        attrs["kernel_shape"] != [8, 8]):
                    raise ValueError("Expected a full-spatial 8×8 average pool")
                instructions.append(f"average_pool({source}, {dest}, {result.size}, "
                                    f"{source_shape[2] * source_shape[3]});")
            elif op == "Softmax":
                if attrs.get("axis", -1) not in (-1, 1):
                    raise ValueError("Unsupported softmax axis")
                instructions.append(f"softmax({source}, {dest}, {result.size});")
                print(f"#define NETWORK_SCORES {dest}", file=stream)
            else:
                raise ValueError(f"Unsupported operation {op}")
        print("static void run_network(void)\n{", file=stream)
        for instruction in instructions:
            print(f"    {instruction}", file=stream)
        print("}", file=stream)
    return scores[0]


if __name__ == "__main__":
    main()
