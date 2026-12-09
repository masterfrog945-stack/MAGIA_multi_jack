"""Round-2 whole-network tables: dual-path RedMulE with firmware v2 vs. the in-FMA runs.

Firmware v2 compiles the MAC code as the in-FMA runs did (integer builds: mac_part identical
but for the jack_fmt constant), so cycle differences now come from the hardware.
Reads results/v2/network/dp2-<policy>-s0.log (exact plans), results/v2/outshift/
dps2-<policy>-s0.log (one job per block), the in-FMA logs (../mixed/results/rtl) and
results/outshift/accuracy.json. Writes results/v2/v2_tables.{md,json}.
"""
import json
from pathlib import Path

from network_table import NODES, RUNS, old_log, parse

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
V2 = RES / "v2"


def full(policy):
    return {"all4": "4" * 10, "all8": "8" * 10}.get(policy, policy)


def run(path):
    return parse(path) if path.exists() else None


def main():
    acc = {r["policy"]: r for r in json.loads((RES / "outshift/accuracy.json").read_text())["results"]}
    data = {}
    for policy, how, top1 in RUNS:
        data[policy] = dict(how=how, top1=top1, old=parse(old_log(policy)),
                            exact=run(V2 / f"network/dp2-{policy}-s0.log"),
                            shift=run(V2 / f"outshift/dps2-{policy}-s0.log"),
                            accuracy=acc.get(full(policy)))
    fp16 = data["all16"]["exact"]["interval"] if data["all16"]["exact"] else None
    old16 = data["all16"]["old"]["interval"]

    def ok(r):
        return f"{r['status']} {r['hashes'] - r['bad']}/{r['hashes']}"

    t1 = ["| Policy | How chosen | Cycles, dual-path | Cycles, in-FMA | Difference | Result, hashes | "
          "RedMulE busy, tile 0 | vs FP16 | Test Top-1 |",
          "| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |"]
    t2 = ["| Policy | Cycles, exact plans | Cycles, one job per block | Change | vs FP16 | "
          "Jobs per tile | Result, hashes | Test Top-1, exact | Test Top-1, one job |",
          "| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |"]
    for policy, how, top1 in RUNS:
        d = data[policy]
        e, s, o = d["exact"], d["shift"], d["old"]
        if e and e["interval"]:
            diff = e["interval"] - o["interval"]
            vs = f"{(e['interval'] / fp16 - 1) * 100:+.0f}%" if fp16 and policy != "all16" else "--"
            t1.append(f"| {policy} | {how} | {e['interval']:,} | {o['interval']:,} | {diff:+,} "
                      f"({diff / o['interval'] * 100:+.2f}%) | {ok(e)} | "
                      f"{e['redmule_busy'].get(0, 0):,} ({e['redmule_jobs'].get(0, 0)} jobs) | {vs} | {top1:.2f}% |")
        else:
            t1.append(f"| {policy} | {how} | (running) | {o['interval']:,} | | | | | {top1:.2f}% |")
        if policy == "all16":
            continue
        a = d["accuracy"]
        if s and s["interval"] and e and e["interval"]:
            t2.append(f"| {policy} | {e['interval']:,} | {s['interval']:,} | "
                      f"{(s['interval'] / e['interval'] - 1) * 100:+.1f}% | "
                      f"{(s['interval'] / fp16 - 1) * 100:+.0f}% | "
                      f"{e['redmule_jobs'].get(0, 0)} -> {s['redmule_jobs'].get(0, 0)} | {ok(s)} | "
                      f"{a['exact_top1_percent']:.2f}% | {a['shifted_top1_percent']:.2f}% |")
        else:
            t2.append(f"| {policy} | {e['interval'] if e else '(running)'} | (running) | | | | | "
                      f"{a['exact_top1_percent']:.2f}% | {a['shifted_top1_percent']:.2f}% |")
    lines = ["## Exact plans (same plans and MAC code as the in-FMA runs)", ""] + t1 + [
        "", "## One RedMulE job per block with the output shift", ""] + t2
    # Per-node layer-cycle differences to the in-FMA runs (hart 0)
    lines += ["", "## Per-node layer cycles, dual-path v2 minus in-FMA (hart 0)", "",
              "| Policy | " + " | ".join(f"node {n}" for n in NODES) + " |",
              "| --- |" + " ---: |" * len(NODES)]
    for policy, _, _ in RUNS:
        e, o = data[policy]["exact"], data[policy]["old"]
        if e and e["nodes"]:
            lines.append(f"| {policy} | " + " | ".join(
                f"{e['nodes'][n]['layer'] - o['nodes'][n]['layer']:+,}" for n in NODES) + " |")
    text = "\n".join(lines) + "\n"
    V2.mkdir(parents=True, exist_ok=True)
    (V2 / "v2_tables.md").write_text(text, encoding="utf-8")
    (V2 / "v2_tables.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
