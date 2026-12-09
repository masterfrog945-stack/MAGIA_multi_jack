"""Whole-network runs on the clocked MAGIA RTL: dual-path RedMulE vs. the in-FMA version.

New logs: results/network/dp-<policy>-s0.log (run_policy.sh). Old logs (in-FMA RedMulE,
same MAGIA, SDK, image and flags): ../mixed/results/rtl/haqv3f-<policy>-s0.log and
fp16-all16-s0.log. Per run: tile-0 interval, PASS, layer hashes (bad=0 on every hart and
node), per-node cycles of hart 0, and the RedMulE busy cycles of every tile from the
REDMULE_JOB monitor lines. Writes results/network/network_table.{md,json}.
"""
import json
import re
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
NEW = HERE.parent / "results/network"
OLD = HERE.parents[1] / "mixed/results/rtl"
# (policy, how chosen, test Top-1 from the report's Table tab:policies)
RUNS = [("all16", "RedMulE FP16 mode (E0)", 87.13), ("all4", "all W4A4", 83.41),
        ("8444484448", "HAQ, 25% budget", 86.37), ("8448884448", "HAQ, 50% budget", 86.47),
        ("4848484848", "alternating (table check)", 83.70),
        ("8488884448", "exhaustive best, 75% budget", 86.81),
        ("8448888888", "HAQ, 75% budget", 87.04), ("8888888448", "first search, byte budget", 86.89),
        ("all8", "all W8A8", 87.28)]
NODES = [0, 3, 6, 10, 11, 14, 18, 19, 22, 28]


def parse(path):
    text = path.read_text(encoding="utf-8", errors="replace")
    interval = re.search(r"JACK_RTL_INTERVAL tile=0 cycles=(\d+)", text)
    result = re.search(r"JACK_RESULT predicted=(\d+) expected=(\d+) mismatches=(\d+) status=(\w+)", text)
    nodes = {}
    hashes = 0
    bad = 0
    for hart, node, bits, busy, layer, b in re.findall(
            r"HAQ_NODE hart=(\d+) node=(\d+) bits=(\d+) busy=(\d+) layer=(\d+) bad=(\d+)", text):
        hashes += 1
        bad += int(b)
        if hart == "0":
            nodes[int(node)] = dict(bits=int(bits), busy=int(busy), layer=int(layer))
    jobs = defaultdict(list)
    for tile, cycles in re.findall(r"REDMULE_JOB tile=(\d+) start=\d+ cycles=(\d+)", text):
        jobs[int(tile)].append(int(cycles))
    return dict(interval=int(interval.group(1)) if interval else None,
                status=result.group(4) if result else "MISSING",
                predicted=int(result.group(1)) if result else None,
                hashes=hashes, bad=bad, nodes=nodes,
                redmule_jobs={t: len(v) for t, v in jobs.items()},
                redmule_busy={t: sum(v) for t, v in jobs.items()})


def old_log(policy):
    return OLD / ("fp16-all16-s0.log" if policy == "all16" else f"haqv3f-{policy}-s0.log")


def main():
    table, data = [], {}
    fp16_new = None
    all8_new = None
    for policy, how, top1 in RUNS:
        path = NEW / f"dp-{policy}-s0.log"
        new = parse(path) if path.exists() else None
        old = parse(old_log(policy))
        data[policy] = dict(new=new, old=old, how=how, top1=top1)
        if policy == "all16" and new:
            fp16_new = new["interval"]
        if policy == "all8" and new:
            all8_new = new["interval"]
    for policy, how, top1 in RUNS:
        new, old = data[policy]["new"], data[policy]["old"]
        if not new or not new["interval"]:
            table.append(f"| {policy} | {how} | (not finished) | {old['interval'] / 1e6:.2f} | | | | | {top1:.2f}% |")
            continue
        delta = new["interval"] - old["interval"]
        vs16 = f"{(new['interval'] / fp16_new - 1) * 100:+.0f}%" if fp16_new and policy != "all16" else "--"
        vs8 = f"{(new['interval'] / all8_new - 1) * 100:+.0f}%" if all8_new and policy != "all8" else "--"
        busy0 = new["redmule_busy"].get(0)
        table.append(
            f"| {policy} | {how} | {new['interval']:,} | {old['interval']:,} | {delta:+,} | "
            f"{new['status']} {new['hashes'] - new['bad']}/{new['hashes']} | "
            f"{busy0:,} ({new['redmule_jobs'].get(0, 0)} jobs) | {vs16} / {vs8} | {top1:.2f}% |"
            if busy0 is not None else
            f"| {policy} | {how} | {new['interval']:,} | {old['interval']:,} | {delta:+,} | "
            f"{new['status']} {new['hashes'] - new['bad']}/{new['hashes']} | - | {vs16} / {vs8} | {top1:.2f}% |")
    head = ["| Policy | How chosen | Cycles, dual-path | Cycles, in-FMA (old) | Difference | "
            "Result, hashes | RedMulE busy, tile 0 | vs FP16 / vs all-W8A8 | Test Top-1 |",
            "| --- | --- | ---: | ---: | ---: | --- | ---: | --- | ---: |"]
    (NEW / "network_table.md").write_text("\n".join(head + table) + "\n", encoding="utf-8")
    (NEW / "network_table.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
    print("\n".join(head + table))
    # Per-node differences (hart 0, layer cycles = until the barrier)
    for policy, _, _ in RUNS:
        new, old = data[policy]["new"], data[policy]["old"]
        if not new or not new["nodes"]:
            continue
        diffs = {n: new["nodes"][n]["layer"] - old["nodes"][n]["layer"]
                 for n in NODES if n in new["nodes"] and n in old["nodes"]}
        print(policy, "per-node layer-cycle differences (new - old):", diffs)


if __name__ == "__main__":
    main()
