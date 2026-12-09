"""Build the HAQ latency table from all-W4A4 and all-W8A8 MAGIA RTL runs.

Each Conv/Gemm node quantizes its FP32 input inside the node, so a node's cost
depends only on its own mode and there are no format-dependent edges. A node's
cost is hart 0's interval from entering mac() to leaving the closing tile
barrier, i.e. the slowest tile's critical path. Everything outside the ten MAC
nodes (BN, ReLU, Add, pooling, softmax and barriers) is the fixed cost.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from cost import MODEL_HASH, NODES

NODE = re.compile(r"HAQ_NODE hart=(\d+) node=(\d+) bits=(\d+) busy=(\d+) layer=(\d+) bad=(\d+)")
TOTAL = re.compile(r"JACK_CYCLES hart=0 cycles=(\d+)")
INTERVAL = re.compile(r"JACK_RTL_INTERVAL tile=0 cycles=(\d+)")
RESULT = re.compile(r"JACK_RESULT predicted=(\d+) expected=(\d+) mismatches=(\d+) status=(\w+)")


def parse_run(path):
    text = Path(path).read_text(encoding="utf8", errors="replace")
    nodes = {}
    for hart, node, bits, busy, layer, bad in (map(int, m) for m in NODE.findall(text)):
        if bad:
            raise ValueError(f"{path}: node {node} hart {hart} failed its accumulator check")
        entry = nodes.setdefault(node, {"bits": bits, "busy": {}, "layer": {}})
        if entry["bits"] != bits:
            raise ValueError(f"{path}: inconsistent mode for node {node}")
        entry["busy"][hart] = busy
        entry["layer"][hart] = layer
    result = RESULT.findall(text)
    total, interval = TOTAL.findall(text), INTERVAL.findall(text)
    if sorted(nodes) != list(NODES) or len(result) != 1 or result[0][3] != "PASS" or not total:
        raise ValueError(f"{path}: incomplete or failing run")
    return {"policy": [nodes[n]["bits"] for n in NODES],
            "node_cycles": {n: nodes[n]["layer"][0] for n in NODES},
            "busy_cycles": {n: max(nodes[n]["busy"].values()) for n in NODES},
            "total_cycles": int(total[0]), "rtl_interval": int(interval[0]) if interval else None,
            "prediction": {"predicted": int(result[0][0]), "expected": int(result[0][1])},
            "log_sha256": sha256(Path(path).read_bytes()).hexdigest(), "log": str(path)}


def predict(lut, policy):
    return lut["fixed_cycles"] + sum(lut["node_cycles"][str(n)][str(b)] for n, b in zip(NODES, policy))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("w4a4_log", type=Path)
    parser.add_argument("w8a8_log", type=Path)
    parser.add_argument("--validate", type=Path, nargs="*", default=[], help="mixed-policy run logs")
    parser.add_argument("--platform", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runs = {4: parse_run(args.w4a4_log), 8: parse_run(args.w8a8_log)}
    for bits, run in runs.items():
        if set(run["policy"]) != {bits}:
            raise ValueError(f"Expected an all-W{bits}A{bits} run, got {run['policy']}")
    fixed = {bits: run["total_cycles"] - sum(run["node_cycles"].values()) for bits, run in runs.items()}
    lut = {"model_sha256": MODEL_HASH, "platform": args.platform,
           "evidence": {"method": "hart 0 perf counter, mac() entry to closing barrier; one CIFAR-10 image",
                        "runs": {str(b): {k: v for k, v in r.items() if k != "node_cycles"}
                                 for b, r in runs.items()},
                        "fixed_cycles_by_run": {str(b): v for b, v in fixed.items()}},
           "fixed_cycles": round((fixed[4] + fixed[8]) / 2),
           "node_cycles": {str(n): {str(b): runs[b]["node_cycles"][n] for b in (4, 8)} for n in NODES},
           "edge_cycles": []}
    checks = []
    for path in args.validate:
        run = parse_run(path)
        predicted = predict(lut, run["policy"])
        checks.append({"policy": "".join(map(str, run["policy"])), "measured": run["total_cycles"],
                       "predicted": predicted,
                       "error_percent": round(100 * (predicted - run["total_cycles"]) / run["total_cycles"], 3),
                       "log_sha256": run["log_sha256"]})
    lut["evidence"]["validation"] = checks
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(lut, indent=2) + "\n", encoding="utf8")
    for bits in (4, 8):
        print(f"all-W{bits}A{bits}: total={runs[bits]['total_cycles']} fixed={fixed[bits]}")
    for n in NODES:
        c = lut["node_cycles"][str(n)]
        print(f"node {n:2d}: W4A4 {c['4']:9d}  W8A8 {c['8']:9d}  ratio {c['8'] / c['4']:.2f}")
    for check in checks:
        print(check)


if __name__ == "__main__":
    main()
