"""PyTorch ResNet-8 rebuilt node by node from the SDK FP16 ONNX graph.

The module executes the ONNX nodes in their original order, so the layer
numbering (conv_0 ... conv_8, fc) and the ONNX node indices stay aligned with
the MAGIA deployment. Parameters are the FP16 ONNX values stored as FP32
(lossless), so the module can later be fine-tuned (QAT / HAQ).

MAC layers (Conv, Gemm) carry a `quant` slot. When it is None the layer runs in
plain floating point; mixed_quant.apply_policy() fills it with a LayerQuant
object that fake-quantizes weights / activations and picks the accumulation.

    python models/resnet8.py            # write models/checkpoint.pth, verify vs ONNX Runtime
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
ONNX_PATH = ROOT / "models" / "resnet8_fp16.onnx"
CKPT_PATH = ROOT / "models" / "checkpoint.pth"
ONNX_SHA256 = "d3429b37be86245841473548a6679cacf1f3b3b73925b8ee16b18efa342d4316"
SUPPORTED = {"Conv", "Gemm", "BatchNormalization", "Relu", "Add", "AveragePool", "Reshape", "Softmax"}


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --------------------------------------------------------------------------- graph
def read_onnx_graph(path: Path = ONNX_PATH):
    """Return (nodes, params): a JSON-able node list and {name: float32 array}."""
    import onnx
    from onnx import helper, numpy_helper

    model = onnx.load(str(path))
    graph = model.graph
    params = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    nodes, conv_i, bn_i = [], 0, 0
    for index, node in enumerate(graph.node):
        if node.op_type not in SUPPORTED:
            raise ValueError(f"Unsupported ONNX op {node.op_type} at node {index}")
        attrs = {}
        for a in node.attribute:
            v = helper.get_attribute_value(a)
            attrs[a.name] = v.decode() if isinstance(v, bytes) else (list(v) if isinstance(v, (list, tuple)) else v)
        layer = None
        if node.op_type == "Conv":
            if attrs.get("group", 1) != 1 or attrs.get("dilations", [1, 1]) != [1, 1]:
                raise ValueError(f"Grouped/dilated conv at node {index} is not supported")
            layer, conv_i = f"conv_{conv_i}", conv_i + 1
        elif node.op_type == "Gemm":
            if attrs.get("transA", 0) or attrs.get("alpha", 1.0) != 1.0 or attrs.get("beta", 1.0) != 1.0:
                raise ValueError(f"Unsupported Gemm attributes {attrs}")
            layer = "fc"
        elif node.op_type == "BatchNormalization":
            layer, bn_i = f"bn_{bn_i}", bn_i + 1
        nodes.append({"index": index, "op": node.op_type, "name": node.name,
                      "inputs": list(node.input), "outputs": list(node.output),
                      "attrs": attrs, "layer": layer})
    io = {"input": graph.input[0].name, "output": graph.output[0].name}
    return nodes, params, io


# --------------------------------------------------------------------------- layers
class MacConv2d(nn.Conv2d):
    """Conv2d with ONNX-style asymmetric padding and a quantization slot."""

    def __init__(self, cin, cout, kernel, stride, pads, onnx_index):
        super().__init__(cin, cout, kernel, stride=stride, padding=0, bias=True)
        top, left, bottom, right = pads
        self.pad_lrtb = (left, right, top, bottom)
        self.onnx_index = onnx_index
        self.quant = None

    def forward(self, x):
        if any(self.pad_lrtb):
            x = F.pad(x, self.pad_lrtb)
        if self.quant is not None:
            return self.quant.conv2d(self, x)
        # bias added after the GEMM, as in the RedMulE allconv path (and in LayerQuant)
        return F.conv2d(x, self.weight, None, self.stride) + self.bias.view(1, -1, 1, 1)


class MacLinear(nn.Linear):
    """ONNX Gemm (transB=0) as nn.Linear; weight stored as (out, in)."""

    def __init__(self, fin, fout, onnx_index):
        super().__init__(fin, fout, bias=True)
        self.onnx_index = onnx_index
        self.quant = None

    def forward(self, x):
        if self.quant is not None:
            return self.quant.linear(self, x)
        return F.linear(x, self.weight, self.bias)


class ResNet8(nn.Module):
    def __init__(self, nodes, params, io, fp16_graph=True):
        super().__init__()
        self.nodes = nodes
        self.io = io
        self.fp16_graph = fp16_graph          # round every node output to FP16 like the deployment
        self.layers = nn.ModuleDict()
        self.consts = {}
        for n in nodes:
            op, a = n["op"], n["attrs"]
            if op == "Conv":
                w = params[n["inputs"][1]]
                m = MacConv2d(w.shape[1], w.shape[0], tuple(a["kernel_shape"]), tuple(a.get("strides", [1, 1])),
                              a.get("pads", [0, 0, 0, 0]), n["index"])
                b = params[n["inputs"][2]] if len(n["inputs"]) > 2 else np.zeros(w.shape[0])
                self._load(m, w, b)
                self.layers[n["layer"]] = m
            elif op == "Gemm":
                w = params[n["inputs"][1]]
                w = w if a.get("transB", 0) else w.T
                m = MacLinear(w.shape[1], w.shape[0], n["index"])
                self._load(m, w, params[n["inputs"][2]])
                self.layers[n["layer"]] = m
            elif op == "BatchNormalization":
                scale, bias, mean, var = (params[x] for x in n["inputs"][1:5])
                m = nn.BatchNorm2d(len(scale), eps=float(a.get("epsilon", 1e-5)))
                with torch.no_grad():
                    for t, v in zip((m.weight, m.bias, m.running_mean, m.running_var), (scale, bias, mean, var)):
                        t.copy_(torch.from_numpy(np.asarray(v, np.float32)))
                self.layers[n["layer"]] = m
            elif op == "Reshape":
                self.consts[n["index"]] = [int(v) for v in params[n["inputs"][1]]]
        self.eval()

    @staticmethod
    def _load(module, w, b):
        with torch.no_grad():
            module.weight.copy_(torch.from_numpy(np.asarray(w, np.float32)).reshape(module.weight.shape))
            module.bias.copy_(torch.from_numpy(np.asarray(b, np.float32)))

    @property
    def mac_layers(self) -> dict[str, nn.Module]:
        return {k: v for k, v in self.layers.items() if isinstance(v, (MacConv2d, MacLinear))}

    def forward(self, x, return_logits=False):
        r = (lambda t: t.half().float()) if self.fp16_graph else (lambda t: t)
        env = {self.io["input"]: r(x.float())}
        logits = None
        for n in self.nodes:
            op, a, ins = n["op"], n["attrs"], [env.get(i) for i in n["inputs"]]
            if op in ("Conv", "Gemm", "BatchNormalization"):
                y = self.layers[n["layer"]](ins[0])
            elif op == "Relu":
                y = F.relu(ins[0])
            elif op == "Add":
                y = ins[0] + ins[1]
            elif op == "AveragePool":
                if any(a.get("pads", [0])) or a.get("ceil_mode", 0):
                    raise ValueError("Padded AveragePool not supported")
                y = F.avg_pool2d(ins[0], tuple(a["kernel_shape"]), tuple(a.get("strides", a["kernel_shape"])))
            elif op == "Reshape":
                shape = self.consts[n["index"]]
                y = ins[0].reshape(ins[0].shape[0], *shape[1:])
            elif op == "Softmax":
                logits = ins[0]
                y = F.softmax(ins[0], dim=a.get("axis", -1))
            y = r(y)
            env[n["outputs"][0]] = y
        out = env[self.io["output"]]
        return (out, logits) if return_logits else out


# --------------------------------------------------------------------------- I/O
def build_from_onnx(path: Path = ONNX_PATH, fp16_graph=True) -> ResNet8:
    if sha256(path) != ONNX_SHA256:
        print(f"WARNING: {path} is not the pinned SDK model ({ONNX_SHA256[:12]}...)", file=sys.stderr)
    nodes, params, io = read_onnx_graph(path)
    return ResNet8(nodes, params, io, fp16_graph)


def save_checkpoint(model: ResNet8, path: Path = CKPT_PATH):
    torch.save({"format": "mixed_precision.resnet8.v1",
                "source_onnx_sha256": ONNX_SHA256,
                "note": "FP16 ONNX parameters stored losslessly as FP32",
                "nodes": model.nodes, "io": model.io, "consts": model.consts,
                "state_dict": model.state_dict()}, path)


def load_model(source: str = "checkpoint", fp16_graph=True) -> ResNet8:
    """source='checkpoint' (models/checkpoint.pth, no onnx needed) or 'onnx'."""
    if source == "onnx" or not CKPT_PATH.exists():
        return build_from_onnx(ONNX_PATH, fp16_graph)
    ck = torch.load(CKPT_PATH, map_location="cpu", weights_only=True)
    shapes = {k: v.numpy() for k, v in ck["state_dict"].items()}
    # Rebuild modules with the right shapes, then load the state dict.
    params = {}
    for n in ck["nodes"]:
        if n["op"] in ("Conv", "Gemm"):
            w = shapes[f"layers.{n['layer']}.weight"]
            params[n["inputs"][1]] = w if n["op"] == "Conv" else w.T
            params[n["inputs"][2]] = shapes[f"layers.{n['layer']}.bias"]
        elif n["op"] == "BatchNormalization":
            p = f"layers.{n['layer']}."
            for name, key in zip(n["inputs"][1:5], ("weight", "bias", "running_mean", "running_var")):
                params[name] = shapes[p + key]
        elif n["op"] == "Reshape":
            params[n["inputs"][1]] = np.array(ck["consts"][n["index"]])
    model = ResNet8(ck["nodes"], params, ck["io"], fp16_graph)
    model.load_state_dict(ck["state_dict"])
    return model.eval()


def verify_against_onnxruntime(model: ResNet8, images: np.ndarray, labels: np.ndarray):
    """Run every image through ORT (FP16, batch 1) and the PyTorch FP16-graph model."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(ONNX_PATH), opts, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    ort_out = np.concatenate([sess.run(None, {name: images[i:i + 1].astype(np.float16)})[0]
                              for i in range(len(images))]).astype(np.float32)
    with torch.no_grad():
        pt_out = torch.cat([model(torch.from_numpy(images[i:i + 500].astype(np.float32)))
                            for i in range(0, len(images), 500)]).numpy()
    ort_pred, pt_pred = ort_out.argmax(1), pt_out.argmax(1)
    return {"images": int(len(images)),
            "ort_correct": int((ort_pred == labels).sum()),
            "torch_correct": int((pt_pred == labels).sum()),
            "prediction_agreement": int((ort_pred == pt_pred).sum()),
            "max_abs_prob_diff": float(np.abs(ort_out - pt_out).max())}


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    from data.cifar10 import load_splits

    model = build_from_onnx()
    save_checkpoint(model)
    reloaded = load_model("checkpoint")
    x = torch.rand(4, 3, 32, 32) * 255
    with torch.no_grad():
        assert torch.equal(model(x), reloaded(x)), "checkpoint round trip changed the outputs"
    print(f"wrote {CKPT_PATH.relative_to(ROOT)} ({sum(p.numel() for p in model.parameters()):,} parameters)")
    full = load_splits()["test_full"]
    report = verify_against_onnxruntime(reloaded, full.x, full.y)
    print("PyTorch FP16-graph model vs ONNX Runtime on the 10,000 CIFAR-10 test images:")
    for k, v in report.items():
        print(f"  {k:22s} {v}")
