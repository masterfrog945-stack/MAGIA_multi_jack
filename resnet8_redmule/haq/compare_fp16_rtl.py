"""Per-layer cycles of the all-FP16, all-W4A4 and all-W8A8 runs on the clocked MAGIA RTL.

All three runs use the same simulator binary, firmware (haq_mac.h), CIFAR-10 test image 0
and hart 0 perf counter (mac() entry to the closing barrier). Non-MAC time is the network
interval minus the ten MAC layers.

Usage: python compare_fp16_rtl.py [OUT.json]   (default results/fp16_vs_int_rtl.json)
"""

import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
RTL = ROOT / "jack_redmule_hw/mixed/results/rtl"
RUNS = {"FP16": RTL / "fp16-all16-s0.log", "W4A4": RTL / "haqv3f-all4-s0.log",
        "W8A8": RTL / "haqv3f-all8-s0.log"}
ACCURACY = {"FP16": ("test_accuracy_fp16.json", None), "W4A4": ("test_accuracy_latency.json", "4444444444"),
            "W8A8": ("test_accuracy_latency.json", "8888888888")}
NODE = re.compile(r"HAQ_NODE hart=(\d) node=(\d+) bits=(\d+) busy=(\d+) layer=(\d+) bad=(\d+)")


def parse(path):
    text = path.read_text(encoding="utf8", errors="replace")
    layers, bad = {}, 0
    for match in NODE.finditer(text):
        hart, node, bits, busy, layer, failed = map(int, match.groups())
        bad += failed
        if hart == 0:
            layers[node] = {"bits": bits, "busy": busy, "layer": layer}
    interval = int(re.search(r"JACK_RTL_INTERVAL tile=0 cycles=(\d+)", text).group(1))
    result = re.search(r"JACK_RESULT predicted=(\d+) expected=(\d+) mismatches=(\d+) status=(\w+)", text)
    hashes = len(NODE.findall(text))
    return {"interval": interval, "layers": layers, "hash_checks": hashes, "hash_failures": bad,
            "predicted": int(result.group(1)), "mismatches": int(result.group(3)),
            "status": result.group(4)}


def top1(name):
    path = Path(__file__).resolve().parent / "results" / ACCURACY[name][0]
    data = json.loads(path.read_text(encoding="utf8"))
    if ACCURACY[name][1] is None:
        return 100 * data["correct"] / data["images"]
    for entry in data["results"]:
        if entry["policy"] == ACCURACY[name][1]:
            return entry["top1_percent"]
    raise KeyError(name)


def main():
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else \
        Path(__file__).resolve().parent / "results/fp16_vs_int_rtl.json"
    runs = {name: parse(path) for name, path in RUNS.items()}
    nodes = sorted(runs["FP16"]["layers"])
    for run in runs.values():
        run["mac_total"] = sum(run["layers"][n]["layer"] for n in nodes)
        run["non_mac"] = run["interval"] - run["mac_total"]
    fp16 = runs["FP16"]
    summary = {"runs": runs, "top1": {name: top1(name) for name in RUNS},
               "speedup_vs_fp16": {name: fp16["interval"] / run["interval"] for name, run in runs.items()}}
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")

    print("| Node | FP16 | W4A4 | W8A8 | FP16 / W4A4 | FP16 / W8A8 |")
    print("|---:|---:|---:|---:|---:|---:|")
    for n in nodes:
        f, a, b = (runs[k]["layers"][n]["layer"] for k in ("FP16", "W4A4", "W8A8"))
        print(f"| {n} | {f:,} | {a:,} | {b:,} | {f / a:.2f} | {f / b:.2f} |")
    f, a, b = (runs[k]["mac_total"] for k in ("FP16", "W4A4", "W8A8"))
    print(f"| MAC layers | {f:,} | {a:,} | {b:,} | {f / a:.2f} | {f / b:.2f} |")
    f, a, b = (runs[k]["non_mac"] for k in ("FP16", "W4A4", "W8A8"))
    print(f"| other ops | {f:,} | {a:,} | {b:,} | | |")
    f, a, b = (runs[k]["interval"] for k in ("FP16", "W4A4", "W8A8"))
    print(f"| network | {f:,} | {a:,} | {b:,} | {f / a:.2f} | {f / b:.2f} |")
    for name, run in runs.items():
        print(f"{name}: {run['status']}, predicted {run['predicted']}, {run['hash_checks']} hash checks, "
              f"{run['hash_failures']} failed, Top-1 {summary['top1'][name]}")


if __name__ == "__main__":
    main()
