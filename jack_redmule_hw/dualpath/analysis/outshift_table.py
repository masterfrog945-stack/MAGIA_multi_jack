"""One RedMulE job per block (output shift) vs. the exact INT16-safe plans, dual-path RTL.

Reads results/network/dp-<policy>-s0.log (exact: W8A8 blocks split into 2 to 8 jobs, shift 0),
results/outshift/network/dps-<policy>-s0.log (one job per block, per-layer output shift) and
results/outshift/accuracy.json (evaluate_outshift.py, 10,000 CIFAR-10 test images). Writes
results/outshift/outshift_table.{md,json}.
"""
import json
from pathlib import Path

from network_table import parse

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
POLICIES = ["all4", "8444484448", "8448884448", "4848484848", "8488884448", "8448888888",
            "8888888448", "all8"]


def full(policy):
    return {"all4": "4" * 10, "all8": "8" * 10}.get(policy, policy)


def main():
    acc_path = RES / "outshift/accuracy.json"
    acc = {r["policy"]: r for r in json.loads(acc_path.read_text())["results"]} if acc_path.exists() else {}
    fp16 = RES / "network/dp-all16-s0.log"
    fp16 = parse(fp16)["interval"] if fp16.exists() else None
    rows, data = [], {}
    for p in POLICIES:
        exact_log = RES / f"network/dp-{p}-s0.log"
        shift_log = RES / f"outshift/network/dps-{p}-s0.log"
        e = parse(exact_log) if exact_log.exists() else None
        s = parse(shift_log) if shift_log.exists() else None
        a = acc.get(full(p), {})
        data[p] = dict(exact=e, shifted=s, accuracy=a)
        def cyc(r):
            return f"{r['interval']:,}" if r and r["interval"] else "(running)"
        def res(r):
            return f"{r['status']} {r['hashes'] - r['bad']}/{r['hashes']}" if r and r["interval"] else ""
        def jobs(r):
            return f"{r['redmule_jobs'].get(0, 0):,} / {r['redmule_busy'].get(0, 0):,}" if r and r["interval"] else ""
        change = (f"{(s['interval'] / e['interval'] - 1) * 100:+.1f}%"
                  if e and s and e["interval"] and s["interval"] else "")
        vs16 = (f"{(s['interval'] / fp16 - 1) * 100:+.0f}%" if fp16 and s and s["interval"] else "")
        top = (f"{a['exact_top1_percent']:.2f}% / {a['shifted_top1_percent']:.2f}% ({a['delta_points']:+.2f})"
               if a else "")
        shifts = " ".join(str(v) for v in a.get("out_shift", {}).values()) if a else ""
        rows.append(f"| {p} | {cyc(e)} | {cyc(s)} | {change} | {vs16} | {jobs(e)} | {jobs(s)} | "
                    f"{res(e)} | {res(s)} | {top} | {shifts} |")
    head = ["| Policy | Cycles, exact plans | Cycles, one job per block | Change | One job vs FP16 | "
            "Tile-0 jobs / busy, exact | Tile-0 jobs / busy, one job | Result, exact | "
            "Result, one job | Test Top-1 exact / one job (points) | Output shift per node |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- |"]
    (RES / "outshift").mkdir(exist_ok=True)
    (RES / "outshift/outshift_table.md").write_text("\n".join(head + rows) + "\n", encoding="utf-8")
    (RES / "outshift/outshift_table.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
    print("\n".join(head + rows))


if __name__ == "__main__":
    main()
