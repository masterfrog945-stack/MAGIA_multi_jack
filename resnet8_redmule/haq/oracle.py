"""Compare searched policies with the exhaustive validation table.

For each budget, report the best feasible policy in the 1,024-entry table
(ties broken by lower cost) and the rank of each searched policy among the
feasible ones. Uses validation accuracy only; test labels are never read.
"""
import argparse
import json
from pathlib import Path

from cost import NODES, load_cost


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, default=Path(__file__).parent / "results/exhaustive_validation.json")
    parser.add_argument("--latency-table", type=Path)
    parser.add_argument("--searched", type=Path, nargs="*", default=[], help="search.py output JSONs")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    table = json.loads(args.table.read_text(encoding="utf8"))
    if table["nodes"] != list(NODES):
        raise ValueError("Exhaustive table uses another node order")
    cost = load_cost(args.latency_table)
    rows = [(p, acc, cost([int(c) for c in p])) for p, acc in table["top1"].items()]
    reports = []
    for path in args.searched:
        result = json.loads(path.read_text(encoding="utf8"))
        budget = result["resource_budget"]
        picked = "".join(map(str, result["policy"]))
        feasible = sorted((r for r in rows if r[2] <= budget), key=lambda r: (-r[1], r[2], r[0]))
        rank = next(i for i, r in enumerate(feasible, 1) if r[0] == picked)
        best = feasible[0]
        report = {"search": str(path), "budget": budget, "feasible": len(feasible),
                  "picked": {"policy": picked, "validation": table["top1"][picked], "cost": cost(result["policy"]),
                             "rank": rank},
                  "oracle": {"policy": best[0], "validation": best[1], "cost": best[2]},
                  "gap_points": round(100 * (best[1] - table["top1"][picked]), 2),
                  "unique_evaluated": result["search"]["unique_evaluated"]}
        reports.append(report)
        print(json.dumps(report))
    if args.output:
        args.output.write_text(json.dumps({"table": str(args.table), "cost_model": cost.metadata.get("metric"),
                                           "reports": reports}, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
