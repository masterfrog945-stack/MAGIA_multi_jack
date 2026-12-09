"""ResNet-8 resource constraints for the two physical Jack modes W4A4/W8A8.

Packed weight bytes are exact for M padded to 8 and packed K padded to
16 uint16 words. They exclude scales, bias, firmware, activations and transfers.

A latency table is a JSON object with model_sha256, platform, evidence,
fixed_cycles, node_cycles and edge_cycles. node_cycles maps each node ID to
{"4": cycles, "8": cycles}. Each edge_cycles entry has src, dst and a
cycles object with keys "4/4", "4/8", "8/4", "8/8". Specify every edge
with a format-dependent cost (including residual edges where applicable).
Use an empty edge list only if all conversions are covered by node timings.
All costs must use the same execution platform, timing scope and clock.
The sum of measured components is a prediction of whole-network latency.
"""
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path


NODES = (0, 3, 6, 10, 11, 14, 18, 19, 22, 28)
MODES = (4, 8)
MODEL_HASH = "d3429b37be86245841473548a6679cacf1f3b3b73925b8ee16b18efa342d4316"
CALIBRATION = Path(__file__).resolve().parents[1] / "int4/optimized_reconstruct/calibration.json"


def packed_weight_bytes(rows, width, bits):
    if bits not in MODES or min(rows, width) <= 0:
        raise ValueError("Expected positive M,K and W4A4 or W8A8")
    lanes_per_word = 16 // bits
    rows = (rows + 7) // 8 * 8
    words = (width + lanes_per_word - 1) // lanes_per_word
    return rows * ((words + 15) // 16 * 16) * 2


def check_cycles(n):
    if type(n) not in (int, float) or not math.isfinite(n) or n < 0:
        raise ValueError("Expected a finite nonnegative cycle count")
    return n


@dataclass
class CostModel:
    shapes: list
    layers: list
    edges: list
    fixed: float
    metadata: dict

    def __call__(self, policy):
        if len(policy) != len(NODES) or any(b not in MODES for b in policy):
            raise ValueError("Expected one W4A4/W8A8 decision for each MAC node")
        nodes = sum(cost[mode] for mode, cost in zip(policy, self.layers))
        changes = sum(table[(policy[s], policy[d])] for s, d, table in self.edges)
        return self.fixed + nodes + changes


def load_cost(path=None):
    with CALIBRATION.open(encoding="utf8") as f:
        calibration = json.load(f)
    if (calibration["model_sha256"] != MODEL_HASH
            or tuple(layer["node"] for layer in calibration["layers"]) != NODES):
        raise ValueError("Unexpected model or node order")
    shapes = [layer["weight_shape_MK"] for layer in calibration["layers"]]
    if path is None:
        layers = [{mode: packed_weight_bytes(m, k, mode) for mode in MODES} for m, k in shapes]
        metadata = {"metric": "packed_weight_bytes", "unit": "bytes",
                    "scope": "Sum of padded uint16 weight matrices in the firmware fixture; "
                             "excludes metadata, activations, DMA traffic and runtime.",
                    "provenance": "Exact size for the target packing layout."}
        return CostModel(shapes, layers, [], 0, metadata)

    data = Path(path).read_bytes()
    result = json.loads(data)
    if result["model_sha256"] != MODEL_HASH or not result["platform"] or not result["evidence"]:
        raise ValueError("Latency LUT must identify the pinned model, platform and measurement evidence")
    if set(result["node_cycles"]) != {str(n) for n in NODES}:
        raise ValueError("Latency LUT has missing or extra MAC nodes")
    layers = [{b: check_cycles(result["node_cycles"][str(n)][str(b)]) for b in MODES} for n in NODES]
    edges = []
    seen = set()
    for edge in result["edge_cycles"]:
        s, d = NODES.index(edge["src"]), NODES.index(edge["dst"])
        if s >= d or (s, d) in seen:
            raise ValueError("Duplicate or non-forward format transition")
        table = {(a, b): check_cycles(edge["cycles"][f"{a}/{b}"]) for a, b in product(MODES, repeat=2)}
        edges.append((s, d, table))
        seen.add((s, d))
    metadata = {"metric": "predicted_cycles", "unit": "cycles", "platform": result["platform"],
                "evidence": result["evidence"], "lut_sha256": sha256(data).hexdigest(),
                "scope": "Sum of supplied node, edge and fixed cycle costs. "
                         "Confirm the winner by end-to-end measurement."}
    return CostModel(shapes, layers, edges, check_cycles(result["fixed_cycles"]), metadata)
