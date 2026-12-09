"""Fix the reported policy per latency budget, using validation data only.

For each budget, the DDPG pick is the most accurate of the seeds' winners (ties go
to the lower predicted latency). The exhaustive pick is the most accurate of all
1,024 policies within the same budget. Both picks use the same held-out training
images, so test labels play no part in the choice.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

from cost import load_cost

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--searches", type=Path, default=HERE / "results/latency_search")
    parser.add_argument("--latency-table", type=Path, default=HERE / "results/latency_lut_rtl.json")
    parser.add_argument("--table", type=Path, default=HERE / "results/exhaustive_validation.json")
    parser.add_argument("--output", type=Path, default=HERE / "results/latency_search/selected.json")
    args = parser.parse_args()
    cost = load_cost(args.latency_table)
    table = json.loads(args.table.read_text(encoding="utf8"))["top1"]
    lo, hi = cost([4] * 10), cost([8] * 10)
    groups = defaultdict(list)
    for path in sorted(args.searches.glob("b*_s*.json")):
        match = re.fullmatch(r"b(\d+)_s(\d+)", path.stem)
        result = json.loads(path.read_text(encoding="utf8"))
        groups[int(match[1])].append((path.name, result))
    budgets = []
    for pct, runs in sorted(groups.items()):
        budget = runs[0][1]["resource_budget"]
        winners = [("".join(map(str, r["policy"])), r["validation"]["top1"], r["resource"], name,
                    r["search"]["unique_evaluated"]) for name, r in runs]
        ddpg = min(winners, key=lambda w: (-w[1], w[2]))
        feasible = [(p, a, cost([int(c) for c in p])) for p, a in table.items()]
        feasible = [r for r in feasible if r[2] <= budget]
        oracle = min(feasible, key=lambda r: (-r[1], r[2]))
        rank = 1 + sum(1 for r in feasible if (-r[1], r[2]) < (-table[ddpg[0]], ddpg[2]))
        budgets.append({
            "budget_percent_of_gap": pct, "budget_cycles": budget,
            "budget_fraction_of_all8": round(budget / hi, 4),
            "ddpg": {"policy": ddpg[0], "validation": ddpg[1], "cycles": ddpg[2], "from": ddpg[3],
                     "rank_among_feasible": rank, "feasible": len(feasible)},
            "ddpg_seeds": [{"policy": w[0], "validation": w[1], "cycles": w[2], "file": w[3],
                            "unique_evaluated": w[4]} for w in winners],
            "exhaustive": {"policy": oracle[0], "validation": oracle[1], "cycles": oracle[2]},
        })
        print(f"{pct}%: budget {budget / 1e6:.2f}M  DDPG {ddpg[0]} {ddpg[1]:.3f} {ddpg[2] / 1e6:.2f}M "
              f"(rank {rank}/{len(feasible)})  exhaustive {oracle[0]} {oracle[1]:.3f} {oracle[2] / 1e6:.2f}M")
    summary = {"all4_cycles": lo, "all8_cycles": hi, "latency_table": str(args.latency_table.name),
               "selection": "validation Top-1 (1,000 held-out training images), ties to lower cycles",
               "budgets": budgets}
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
