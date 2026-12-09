"""Plot validation Top-1 against cost for all 1,024 W4A4/W8A8 policies.

Grey dots are every policy in the exhaustive validation table, the blue line is
its Pareto front, and orange marks are the policies that search.py picked under
each budget (dotted verticals). Cost is predicted cycles from a latency table,
or packed weight bytes without one.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cost import NODES, load_cost

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
FRONT, PICK, ALL = "#2a78d6", "#eb6834", "#b9b8b2"


def pareto(rows):
    front, best = [], -1
    for policy, acc, cost in sorted(rows, key=lambda r: (r[2], -r[1])):
        if acc > best:
            front.append((policy, acc, cost))
            best = acc
    return front


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, default=Path(__file__).parent / "results/exhaustive_validation.json")
    parser.add_argument("--latency-table", type=Path)
    parser.add_argument("--searched", type=Path, nargs="*", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    table = json.loads(args.table.read_text(encoding="utf8"))
    assert table["nodes"] == list(NODES)
    cost = load_cost(args.latency_table)
    latency = args.latency_table is not None
    scale = 1e6 if latency else 1e3
    rows = [(p, 100 * a, cost([int(c) for c in p]) / scale) for p, a in table["top1"].items()]
    front = pareto(rows)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=200, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.scatter([r[2] for r in rows], [r[1] for r in rows], s=8, color=ALL, linewidths=0,
               label=f"All {len(rows)} policies")
    ax.plot([r[2] for r in front], [r[1] for r in front], color=FRONT, linewidth=2,
            marker="o", markersize=4, label="Pareto front (exhaustive)")
    labelled = set()
    for path in args.searched:
        result = json.loads(path.read_text(encoding="utf8"))
        picked = "".join(map(str, result["policy"]))
        x, y = cost(result["policy"]) / scale, 100 * table["top1"][picked]
        ax.axvline(result["resource_budget"] / scale, color=MUTED, linewidth=0.8, linestyle=":")
        ax.scatter([x], [y], s=70, marker="D", color=PICK, edgecolors=SURFACE, linewidths=1.5, zorder=5,
                   label="DDPG pick under budget (dotted)" if not labelled else None)
        ax.annotate(picked, (x, y), xytext=(6, -12), textcoords="offset points", fontsize=8, color=INK)
        labelled.add(picked)
    for name, policy in (("all W4A4", "4" * len(NODES)), ("all W8A8", "8" * len(NODES))):
        r = next(r for r in rows if r[0] == policy)
        ax.annotate(name, (r[2], r[1]), xytext=(6, 4), textcoords="offset points", fontsize=8, color=MUTED)
    ax.set_xlabel("Predicted cycles (millions), MAGIA RTL latency table" if latency
                  else "Packed weight size (kB)")
    ax.set_ylabel(f"Validation Top-1 (%), {table['samples']} held-out training images")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, labelcolor=INK)
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, facecolor=SURFACE)
    print(f"wrote {args.output}; front: " + ", ".join(f"{p} {a:.1f}% @ {c:.3f}" for p, a, c in front))


if __name__ == "__main__":
    main()
