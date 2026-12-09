"""Training-only layer diagnostics; never changes the selected quantization."""
import json
import numpy as np
from reference import ResNet8, MAC_NODES, im2col, quantize_activation
from optimize import HERE, MODEL, dataset, input_tensor


def main():
    data, _, val = dataset()
    # Balanced subset of the existing held-out TRAIN split, 25 images/class.
    indices = np.sort(np.concatenate([val[data[val, 0] == c][:25] for c in range(10)]))
    teacher = ResNet8(MODEL)
    original = ResNet8(MODEL)
    original.load_quantization(HERE / "results")
    optimized = ResNet8(MODEL)
    optimized.load_quantization(HERE / "optimized_reconstruct")
    totals = {i: dict(count=0, power=0., old_sse=0., new_sse=0., weight_only_sse=0.,
                     activation_only_sse=0., local_both_sse=0., clipped=0, input_count=0,
                     error_sum=np.zeros(teacher.weights[i]["shape"][0], np.float64)) for i in MAC_NODES}
    correct = dict(teacher=0, original=0, optimized=0)
    for begin in range(0, len(indices), 16):
        rows = data[indices[begin:begin+16]]
        images = rows[:, 1:].reshape(-1, 3, 32, 32).astype(np.float32)
        captures = []
        for name, model, quantized in [("teacher", teacher, False), ("original", original, True), ("optimized", optimized, True)]:
            capture = {}
            scores = model.forward(images, quantized=quantized, capture=capture)
            correct[name] += int((scores.argmax(1) == rows[:, 0]).sum())
            captures.append(capture)
        fp, old, new = captures
        for i in MAC_NODES:
            stat = totals[i]
            node, attrs = teacher.nodes[i]
            def rows_of(y):
                return y.transpose(0, 2, 3, 1).reshape(-1, y.shape[1]) if y.ndim == 4 else y
            target = rows_of(fp[i]).astype(np.float64)
            error = rows_of(old[i]).astype(np.float64) - target
            stat["count"] += len(target)
            stat["power"] += float(np.square(target).sum())
            stat["old_sse"] += float(np.square(error).sum())
            stat["new_sse"] += float(np.square(rows_of(new[i]).astype(np.float64)-target).sum())
            stat["error_sum"] += error.sum(axis=0)
            # Local error isolates this MAC using identical full-precision inputs.
            x = input_tensor(teacher, i, images, fp)
            params = original.activation[str(i)]
            restored = (quantize_activation(x, params).astype(np.float32)-params["zero_point"])*params["scale"]
            def matrix(value):
                if node.op_type == "Gemm":
                    return value
                return im2col(value, tuple(teacher.constants[node.input[1]].shape[2:]),
                              attrs.get("strides", [1, 1]), attrs.get("pads", [0, 0, 0, 0]))[0]
            xf, xq = matrix(x), matrix(restored)
            wf = original.weights[i]["float"]
            wq = original.weights[i]["q"].astype(np.float32)*original.weights[i]["scale"][:, None]
            bias = teacher.constants[node.input[2]]
            for key, mx, mw in [("weight_only_sse", xf, wq), ("activation_only_sse", xq, wf), ("local_both_sse", xq, wq)]:
                stat[key] += float(np.square((mx @ mw.T + bias).astype(np.float64)-target).sum())
            # True clipping, not occupancy of zero/end-point codes.
            actual_input = input_tensor(original, i, images, old)
            rounded = np.rint(actual_input / np.float32(params["scale"]))+params["zero_point"]
            stat["clipped"] += int(((rounded < -8) | (rounded > 7)).sum())
            stat["input_count"] += actual_input.size
    layers = []
    for i, s in totals.items():
        power = max(s["power"], 1e-30)
        layers.append(dict(node=i, original_output_nmse=s["old_sse"]/power,
                           optimized_output_nmse=s["new_sse"]/power,
                           channel_mean_bias_fraction=float(np.square(s["error_sum"]).sum()/s["count"]/max(s["old_sse"], 1e-30)),
                           local_weight_only_nmse=s["weight_only_sse"]/power,
                           local_activation_only_nmse=s["activation_only_sse"]/power,
                           local_both_nmse=s["local_both_sse"]/power,
                           original_input_clipped_percent=100*s["clipped"]/s["input_count"]))
    result = dict(split="CIFAR-10 train heldout diagnostic subset", samples=len(indices),
                  indices=indices.tolist(), correct=correct, layers=layers,
                  note="Local weight-only/activation-only errors use FP32 MAC on dequantized values and identical teacher inputs; diagnostic ablations only. Original/optimized full-network errors use the real INT32 reference.")
    out = HERE / "diagnostics"
    out.mkdir(exist_ok=True)
    (out / "layers.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(dict(samples=len(indices), correct=correct, layers=layers), indent=2))


if __name__ == "__main__":
    main()
