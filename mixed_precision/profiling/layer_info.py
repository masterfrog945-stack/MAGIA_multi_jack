"""Per-layer shapes, MACs and GEMM sizes of every Conv / Gemm in an ONNX model.

    python profiling/layer_info.py models/resnet8_fp16.onnx

Needs only `onnx` and `numpy`. Writes results/layer_info.csv and .json.

Two GEMM views are reported for each convolution (im2col, group = 1):

* logical GEMM  X_col[M x K] @ W_col[K x N] = Y[M x N]
      M = H_out * W_out      (output positions, batch 1)
      K = C_in * k_h * k_w
      N = C_out
* MAGIA / RedMulE view, as dispatched by the allconv kernel on each of the
  2 x 2 tiles: A[M_rm x K_rm] @ B[K_rm x N_rm]
      M_rm = C_out, K_rm = K rounded up to a multiple of 16, N_rm = M / tiles
  (matches resnet8_redmule/results/allconv-diagnostic/dispatch.json).
MACs = M * K * N per image (unpadded K).
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import onnx
from onnx import helper, numpy_helper, shape_inference

ROOT = Path(__file__).resolve().parents[1]
TILES = 4          # 2 x 2 MAGIA mesh used by the allconv baseline
K_ALIGN = 16       # allconv pads K to a multiple of 16


def dims(value_info):
    return [d.dim_value if d.HasField("dim_value") else None for d in value_info.type.tensor_type.shape.dim]


def layer_table(path: Path) -> list[dict]:
    model = shape_inference.infer_shapes(onnx.load(str(path)))
    graph = model.graph
    weights = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    shapes = {t.name: dims(t) for t in list(graph.input) + list(graph.value_info) + list(graph.output)}
    rows, conv_i = [], 0
    for index, node in enumerate(graph.node):
        if node.op_type not in ("Conv", "Gemm"):
            continue
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        x_shape, y_shape = shapes[node.input[0]], shapes[node.output[0]]
        w = weights[node.input[1]]
        if node.op_type == "Conv":
            layer, conv_i = f"conv_{conv_i}", conv_i + 1
            group = attrs.get("group", 1)
            cout, cin_g, kh, kw = w.shape
            _, _, ho, wo = y_shape
            m, k, n = ho * wo, cin_g * kh * kw, cout
            if group != 1:
                # A grouped conv is `group` independent GEMMs of N = C_out / group each.
                n = cout // group
            kernel, stride, pads = f"{kh}x{kw}", attrs.get("strides", [1, 1]), attrs.get("pads", [0, 0, 0, 0])
        else:
            layer, group = "fc", 1
            wt = w if attrs.get("transB", 0) else w.T            # (out, in)
            m, k, n = x_shape[0] or 1, wt.shape[1], wt.shape[0]
            kernel, stride, pads = "-", [1, 1], [0, 0, 0, 0]
        macs = m * k * n * group
        rows.append({
            "layer": layer, "onnx_node": index, "op": node.op_type, "node_name": node.name,
            "input_shape": "x".join(map(str, x_shape)), "weight_shape": "x".join(map(str, w.shape)),
            "output_shape": "x".join(map(str, y_shape)), "kernel": kernel,
            "stride": "x".join(map(str, stride)), "pads_tlbr": ",".join(map(str, pads)), "group": group,
            "params": int(w.size) + (int(weights[node.input[2]].size) if len(node.input) > 2 else 0),
            "M": m, "K": k, "N": n, "MACs": macs,
            "redmule_M": n if node.op_type == "Conv" else "",
            "redmule_K": math.ceil(k / K_ALIGN) * K_ALIGN if node.op_type == "Conv" else "",
            "redmule_N_per_tile": m // TILES if node.op_type == "Conv" else "",
            "on_redmule": node.op_type == "Conv",     # fc (node 28) still runs on Spatz
            "precision": "FP16",
        })
    return rows


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "models" / "resnet8_fp16.onnx"
    rows = layer_table(path)
    total = sum(r["MACs"] for r in rows)
    hdr = f"{'layer':7} {'node':>4} {'input':>11} {'weight':>11} {'k/s':>7} {'output':>11} " \
          f"{'M':>5} {'K':>4} {'N':>3} {'MACs':>10} {'share':>6}  {'RedMulE MxKxN/tile':>18}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        rm = f"{r['redmule_M']}x{r['redmule_K']}x{r['redmule_N_per_tile']}" if r["on_redmule"] else "(Spatz)"
        print(f"{r['layer']:7} {r['onnx_node']:>4} {r['input_shape']:>11} {r['weight_shape']:>11} "
              f"{r['kernel'] + '/' + r['stride'][0]:>7} {r['output_shape']:>11} {r['M']:>5} {r['K']:>4} "
              f"{r['N']:>3} {r['MACs']:>10,} {100 * r['MACs'] / total:5.1f}%  {rm:>18}")
    print(f"{'total':7} {'':>4} {'':>11} {'':>11} {'':>7} {'':>11} {'':>5} {'':>4} {'':>3} {total:>10,}")
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    with (out / "layer_info.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "layer_info.json").write_text(json.dumps({"model": path.name, "total_macs": total, "layers": rows},
                                                    indent=1) + "\n")
    print(f"\nwrote results/layer_info.csv and results/layer_info.json")


if __name__ == "__main__":
    main()
