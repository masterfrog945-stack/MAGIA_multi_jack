"""Greedy layer-wise mixed-precision search for the nine RedMulE convolutions.

    python search/greedy_search.py                       # three scenarios, BitOPs cost, val split
    python search/greedy_search.py --scenarios all --cost mem_bytes
    python search/greedy_search.py --report-only         # rebuild tables / figure from the CSVs

Algorithm (sensitivity-guided greedy descent)
---------------------------------------------
1. Start with every conv layer at FP16 (fc stays FP16: it runs on Spatz).
2. A move lowers ONE layer to the next cheaper cost level allowed by the
   scenario, e.g. FP16 -> {FP8, INT8} -> {W8A4, W4A8} -> INT4.
3. Every possible move is evaluated on the full val split with the whole
   current policy applied (so interactions between layers are measured, not
   summed). The move with the smallest damage per unit of cost saved is taken:
       score = (KL_new - KL_now) / (cost_now - cost_new)
   KL is the mean KL divergence of the logits from the all-FP16 model on val;
   it is much less noisy than top-1 (one image = 0.02 pp). --metric top1 uses
   the top-1 drop instead.
4. Repeat until every layer is at the cheapest level. The result is a
   trajectory from all-FP16 to all-cheapest.
5. For each accuracy budget B, walk the trajectory and stop before the FIRST
   step whose val top-1 drop exceeds B (see select()); that policy is then
   evaluated ONCE on the held-out test split.

Cost: no measured FP8/INT cycles exist yet (see profiling/hardware_cost.py), so
the cost is an analytic proxy: BitOPs = MACs x weight bits x activation bits
(default), weight bytes, im2col activation bytes, or their sum (mem_bytes).
Under BitOPs and bytes FP8 and INT8 cost the same.

Outputs: results/greedy_trajectory.csv, results/greedy_selected.csv,
results/greedy_search.md, results/greedy_search.png/.svg,
configs/searched/greedy_<scenario>_<budget>pp.json, rows in results/accuracy.csv.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch                                                          # noqa: E402

from evaluate import Evaluator, append_accuracy, compare, result_row  # noqa: E402
from profiling.layer_info import layer_table                          # noqa: E402
from profiling.cycle_model import CycleModel                          # noqa: E402

RESULTS = ROOT / "results"
SEARCHED = ROOT / "configs" / "searched"
CONVS = [f"conv_{i}" for i in range(9)]

# option name -> (weight precision, activation precision)
OPTIONS = {
    "FP16": ("FP16", "FP16"),
    "FP8": ("FP8_E4M3", "FP8_E4M3"),
    "INT8": ("INT8", "INT8"),
    "W8A4": ("INT8", "INT4"),
    "W4A8": ("INT4", "INT8"),
    "INT4": ("INT4", "INT4"),
}
SHORT = {"FP16": "16", "FP8": "F8", "INT8": "I8", "W8A4": "8/4", "W4A8": "4/8", "INT4": "I4"}
BITS = {"FP16": 16, "FP8_E4M3": 8, "INT8": 8, "INT4": 4}
SCENARIOS = {
    "fp16_fp8": ["FP16", "FP8"],                                   # formats RedMulE supports natively
    "int_uniform": ["FP16", "INT8", "INT4"],                       # integer, same width for W and A
    "all": ["FP16", "FP8", "INT8", "W8A4", "W4A8", "INT4"],        # plus mixed W/A integer widths
}
COST_METRICS = ("bitops", "weight_bytes", "act_bytes", "mem_bytes", "cycles", "cycles_dropin")
PREFIX = "greedy"                   # output name prefix (--out-prefix)


class CostModel:
    def __init__(self, metric: str = "bitops"):
        if metric not in COST_METRICS:
            raise ValueError(f"cost must be one of {COST_METRICS}")
        self.metric = metric
        self.info = {l["layer"]: l for l in layer_table(ROOT / "models" / "resnet8_fp16.onnx")}
        # measured-FP16 cycle model (profiling/cycle_model.py): low-precision activations in L2, or drop-in
        self.cycle = {"cycles": CycleModel("lowprec"), "cycles_dropin": CycleModel("dropin")}
        self.fp16 = {m: self.total({c: "FP16" for c in CONVS}, m) for m in COST_METRICS}

    def layer(self, layer: str, option: str, metric: str | None = None) -> float:
        l, (w, a) = self.info[layer], OPTIONS[option]
        wb, ab = BITS[w], BITS[a]
        weights = 1
        for d in l["weight_shape"].split("x"):
            weights *= int(d)
        values = {"bitops": l["MACs"] * wb * ab,
                  "weight_bytes": weights * wb / 8,
                  "act_bytes": l["M"] * l["K"] * ab / 8}
        values["mem_bytes"] = values["weight_bytes"] + values["act_bytes"]
        metric = metric or self.metric
        if metric in self.cycle:
            return self.cycle[metric].layer(layer, w, a)["total"]
        return values[metric]

    def total(self, assign: dict, metric: str | None = None) -> float:
        return sum(self.layer(c, assign[c], metric) for c in CONVS)

    def relative(self, assign: dict) -> dict:
        return {m: self.total(assign, m) / self.fp16[m] for m in COST_METRICS}

    def network_speedup(self, assign: dict) -> float:
        """Whole-network speedup vs the measured FP16 network (low-precision-activation scenario)."""
        cm = self.cycle["cycles"]
        return cm.network_fp16 / cm.network_cycles({c: OPTIONS[o] for c, o in assign.items()})


def policy_from(assign: dict) -> dict:
    return {c: {"weight": OPTIONS[o][0], "activation": OPTIONS[o][1]} for c, o in assign.items()}


class CachedEval:
    """Evaluate assignments on one split, comparing against all-FP16; cache by policy."""

    def __init__(self, ev: Evaluator, split: str, limit: int | None = None):
        self.ev, self.split, self.limit = ev, split, limit
        self.base = ev.baseline(split, limit)
        self.cache, self.calls = {}, 0

    def __call__(self, assign: dict) -> dict:
        key = tuple(assign[c] for c in CONVS)
        if key not in self.cache:
            self.calls += 1
            run = self.ev.run(policy_from(assign), self.split, self.limit)
            self.cache[key] = {"run": run, "top1": run.top1, "correct": run.correct, **compare(run, self.base)}
        return self.cache[key]


def greedy(scenario: str, cost: CostModel, evalf: CachedEval, metric: str = "kl",
           all_moves: bool = False) -> list[dict]:
    """all_moves=False: each layer may only step to its next cheaper cost level (BitOPs levels);
    True: any cheaper format is a candidate (cycle costs are not evenly spaced levels)."""
    opts = SCENARIOS[scenario]
    assign = {c: "FP16" for c in CONVS}
    cur = evalf(assign)
    traj = [traj_row(scenario, 0, "-", "-", "-", assign, cur, cost, 0, 0.0)]
    step = 0
    while True:
        moves = []
        for c in CONVS:
            now = cost.layer(c, assign[c])
            lower = [o for o in opts if cost.layer(c, o) < now]
            if lower and all_moves:
                moves += [(c, o) for o in lower]
            elif lower:
                nxt = max(cost.layer(c, o) for o in lower)
                moves += [(c, o) for o in lower if cost.layer(c, o) == nxt]
        if not moves:
            return traj
        t0, best = time.time(), None
        for c, o in moves:
            cand = {**assign, c: o}
            r = evalf(cand)
            saved = cost.total(assign) - cost.total(cand)
            damage = (r["kl_vs_fp16"] - cur["kl_vs_fp16"]) if metric == "kl" else (cur["top1"] - r["top1"])
            score = damage / saved
            if best is None or score < best[0]:
                best = (score, c, o, r)
        _, c, o, r = best
        step += 1
        old = assign[c]
        assign = {**assign, c: o}
        cur = r
        row = traj_row(scenario, step, c, old, o, assign, cur, cost, len(moves), time.time() - t0)
        traj.append(row)
        print(f"  [{scenario}] step {step:2d}: {c} {old:>4} -> {o:<4}  {cost.metric} {row['rel_' + cost.metric]:.3f}  "
              f"val {row['val_top1']:6.2f} % ({row['val_delta_pp']:+.2f} pp)  "
              f"KL {cur['kl_vs_fp16']:.2e}  [{len(moves)} moves, {row['seconds']:.0f} s]", flush=True)


def traj_row(scenario, step, layer, old, new, assign, r, cost, n_moves, seconds):
    rel = cost.relative(assign)
    return {"scenario": scenario, "step": step, "layer": layer, "from": old, "to": new,
            **{c: assign[c] for c in CONVS},
            "rel_bitops": round(rel["bitops"], 5), "rel_weight_bytes": round(rel["weight_bytes"], 5),
            "rel_act_bytes": round(rel["act_bytes"], 5), "rel_mem_bytes": round(rel["mem_bytes"], 5),
            "rel_cycles": round(rel["cycles"], 5), "rel_cycles_dropin": round(rel["cycles_dropin"], 5),
            "network_speedup": round(cost.network_speedup(assign), 4),
            "val_top1": round(r["top1"], 2), "val_delta_pp": round(r["delta_pp"], 2),
            "val_ci95_pp": round(r["ci95_pp"], 2), "kl_vs_fp16": f"{r['kl_vs_fp16']:.4e}",
            "moves_evaluated": n_moves, "seconds": round(seconds, 1)}


def select(traj: list[dict], budget: float, cost_metric: str = "bitops") -> dict:
    """Standard greedy stopping rule: walk the trajectory and stop before the
    FIRST step whose val top-1 drop exceeds the budget. (Taking the cheapest
    point anywhere under the budget picks lucky noise: val top-1 jitters by
    +-0.3-0.5 pp between neighbouring steps.)"""
    chosen = traj[0]
    for r in traj[1:]:
        if -float(r["val_delta_pp"]) > budget + 1e-9:
            break
        chosen = r
    return chosen


# --------------------------------------------------------------------------- I/O
def write_csv(path: Path, rows: list[dict]):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    return list(csv.DictReader(path.open())) if path.exists() else []


def build_report(meta: dict):
    traj, sel = read_csv(RESULTS / f"{PREFIX}_trajectory.csv"), read_csv(RESULTS / f"{PREFIX}_selected.csv")
    ck = "rel_" + meta.get("cost", "bitops")
    legend = ", ".join(f"{v} = {k}" for k, v in SHORT.items())
    out = ["# Greedy mixed-precision search (ResNet-8, CIFAR-10)", "",
           f"Cost: **{meta.get('cost', 'bitops')}** relative to all-FP16. Ranking metric: "
           f"**{meta.get('metric', 'kl')}**. Search on val ({meta.get('val_images', '?')} images); "
           f"selected policies evaluated once on the held-out test split ({meta.get('test_images', '?')} images). "
           f"Layer codes: {legend}. fc stays FP16.", ""]
    if sel:
        out += ["## Selected policies", "",
                "| Scenario | Budget (pp) | " + " | ".join(c.replace("conv_", "c") for c in CONVS) +
                f" | {meta.get('cost', 'bitops')} | Network speedup | Val top-1 (Δ) | Test top-1 (Δ, 95 % CI) |",
                "|---|---:|" + "---|" * len(CONVS) + "---:|---:|---:|---:|"]
        for r in sel:
            out.append(f"| {r['scenario']} | {r['budget_pp']} | " +
                       " | ".join(SHORT[r[c]] for c in CONVS) +
                       f" | {float(r[ck]):.3f} | {float(r['network_speedup']):.3f}x | "
                       f"{r['val_top1']} ({float(r['val_delta_pp']):+.2f}) | "
                       f"{r['test_top1']} ({float(r['test_delta_pp']):+.2f}, ±{r['test_ci95_pp']}) |")
        out.append("")
    for scenario in dict.fromkeys(r["scenario"] for r in traj):
        rows = [r for r in traj if r["scenario"] == scenario]
        out += [f"## Trajectory: {scenario}", "",
                "| Step | Move | " + " | ".join(c.replace("conv_", "c") for c in CONVS) +
f" | {meta.get('cost', 'bitops')} | Network speedup | Val top-1 | Δ (pp) | KL |",
                "|---:|---|" + "---|" * len(CONVS) + "---:|---:|---:|---:|---:|"]
        for r in rows:
            move = "start" if r["step"] == "0" else f"{r['layer']}: {SHORT[r['from']]}→{SHORT[r['to']]}"
            out.append(f"| {r['step']} | {move} | " + " | ".join(SHORT[r[c]] for c in CONVS) +
                       f" | {float(r[ck]):.3f} | {float(r['network_speedup']):.3f}x | {r['val_top1']} | "
                       f"{float(r['val_delta_pp']):+.2f} | "
                       f"{float(r['kl_vs_fp16']):.2e} |")
        out.append("")
    (RESULTS / f"{PREFIX}_search.md").write_text("\n".join(out), encoding="utf-8")
    if traj:
        plot(traj, sel, meta)


def plot(traj, sel, meta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid, surface = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    colors = ["#2a78d6", "#eb6834", "#1baf7a"]
    names = {"fp16_fp8": "FP16 + FP8 (RedMulE today)", "int_uniform": "FP16 + INT8 + INT4",
             "all": "all formats incl. W8A4 / W4A8"}
    cost = meta.get("cost", "bitops")
    ck = "rel_" + cost
    fig, ax = plt.subplots(figsize=(8.0, 5.0), dpi=150)
    fig.patch.set_facecolor(surface)
    ax.set_facecolor(surface)
    floor = 80.0
    base = float(traj[0]["val_top1"])
    ax.axhline(base, color=ink2, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    for i, scenario in enumerate(dict.fromkeys(r["scenario"] for r in traj)):
        rows = [r for r in traj if r["scenario"] == scenario]
        x = [float(r[ck]) for r in rows]
        y = [float(r["val_top1"]) for r in rows]
        ax.plot(x, y, color=colors[i % 3], linewidth=2, marker="o", markersize=4.5, zorder=3,
                label=names.get(scenario, scenario), clip_on=True)
        for r in sel:
            if r["scenario"] == scenario:
                ax.plot(float(r[ck]), float(r["val_top1"]), marker="o", markersize=9,
                        markerfacecolor="none", markeredgecolor=colors[i % 3], markeredgewidth=1.6, zorder=4)
    if cost == "bitops":
        ax.set_xscale("log", base=2)
        ax.set_xlim(1.08, 0.055)
        ax.set_xticks([1, 0.5, 0.25, 0.125, 0.0625], ["1", "1/2", "1/4", "1/8", "1/16"])
        ax.text(0.058, base + 0.08, f"all-FP16 {base:.2f} %", ha="right", va="bottom", fontsize=8, color=ink2)
    else:
        lo = min(float(r[ck]) for r in traj)
        ax.set_xlim(1.02, lo - 0.02)
    ax.set_ylim(floor, base + 1.0)
    ax.grid(color=grid, linewidth=0.8, zorder=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(colors=ink2, labelsize=8.5)
    what = {"bitops": "BitOPs of the nine convolutions, relative to all-FP16 (log scale; cheaper to the right)",
            "cycles": "Modelled cycles of the nine convolutions (low-precision activations), relative to measured FP16",
            "cycles_dropin": "Modelled cycles of the nine convolutions (drop-in), relative to measured FP16"}
    ax.set_xlabel(what.get(cost, cost) + "\n"
                  f"Rings: policies selected for the accuracy budgets. Points below {floor:.0f} % are off-chart.\n"
                  + ("The two integer scenarios take the same first nine steps (FP16 → INT8), so their lines overlap."
                   if cost == "bitops" else "Cheaper to the right."),
                  color=ink2, fontsize=8.5)
    ax.set_ylabel(f"Top-1 on val ({meta.get('val_images', '?')} images), %", color=ink2, fontsize=8.5)
    ax.set_title(f"Greedy mixed-precision search: accuracy vs. {'BitOPs' if cost == 'bitops' else 'modelled cycles'}",
                 color=ink, fontsize=11, loc="left", pad=24)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=8.5,
              labelcolor=ink, handlelength=1.6, borderaxespad=0.2)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(RESULTS / f"{PREFIX}_search.{ext}", facecolor=surface)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=list(SCENARIOS))
    ap.add_argument("--cost", default="bitops", choices=COST_METRICS)
    ap.add_argument("--metric", default="kl", choices=["kl", "top1"])
    ap.add_argument("--budgets", nargs="+", type=float, default=[0.25, 0.5, 1.0, 2.0],
                    help="allowed val top-1 drop in percentage points")
    ap.add_argument("--limit", type=int, help="first N val/test images only (smoke test; nothing saved)")
    ap.add_argument("--moves", choices=["next", "all"],
                    help="candidate moves per layer (default: next for BitOPs/bytes, all for cycles)")
    ap.add_argument("--out-prefix", default="greedy", help="prefix of the result files")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--from-trajectory", action="store_true",
                    help="reuse results/greedy_trajectory.csv; only redo the budget selection and test runs")
    args = ap.parse_args()
    global PREFIX
    PREFIX = args.out_prefix
    meta_path = RESULTS / f"{PREFIX}_search_meta.json"
    if args.report_only:
        build_report(json.loads(meta_path.read_text()) if meta_path.exists() else {})
        return

    torch.set_grad_enabled(False)
    ev = Evaluator()
    cost = CostModel(args.cost)
    val = CachedEval(ev, "val", args.limit)
    test = CachedEval(ev, "test", args.limit)
    t_start = time.time()
    trajectory, selected = [], []
    saved = read_csv(RESULTS / f"{PREFIX}_trajectory.csv") if args.from_trajectory else []
    if args.from_trajectory and not saved:
        ap.error("results/greedy_trajectory.csv not found")
    old_meta = json.loads(meta_path.read_text()) if args.from_trajectory and meta_path.exists() else {}
    if args.from_trajectory:
        for k, v in old_meta.items():
            if k in ("cost", "metric"):
                setattr(args, k, v)
        if SEARCHED.exists():
            for f in SEARCHED.glob(f"{PREFIX}_*.json"):
                f.unlink()
        # refresh the derived cost columns (older trajectories predate the cycle model)
        for r in saved:
            assign = {c: r[c] for c in CONVS}
            rel = cost.relative(assign)
            r.update(rel_cycles=round(rel["cycles"], 5), rel_cycles_dropin=round(rel["cycles_dropin"], 5),
                     network_speedup=round(cost.network_speedup(assign), 4))
        # the picks are re-evaluated below: drop this prefix's earlier rows from results/accuracy.csv
        acc = RESULTS / "accuracy.csv"
        if acc.exists():
            rows = list(csv.DictReader(acc.open()))
            keep = [x for x in rows if not x["label"].startswith(f"{PREFIX}/")]
            with acc.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(keep)
    for scenario in args.scenarios:
        print(f"scenario {scenario}: options {SCENARIOS[scenario]}")
        if args.from_trajectory:
            traj = [r for r in saved if r["scenario"] == scenario]
        else:
            all_moves = (args.moves or ("all" if args.cost.startswith("cycles") else "next")) == "all"
            traj = greedy(scenario, cost, val, args.metric, all_moves)
        trajectory += traj
        picked = {}
        for b in args.budgets:
            r = select(traj, b, args.cost)
            assign = {c: r[c] for c in CONVS}
            t = test(assign)
            key = tuple(assign[c] for c in CONVS)
            picked.setdefault(key, []).append(b)
            selected.append({"scenario": scenario, "budget_pp": b, "step": r["step"], **assign,
                             **{k: r[k] for k in ("rel_bitops", "rel_weight_bytes", "rel_act_bytes",
                                                  "rel_mem_bytes", "rel_cycles", "rel_cycles_dropin",
                                                  "network_speedup", "val_top1", "val_delta_pp", "val_ci95_pp")},
                             "test_top1": round(t["top1"], 2), "test_delta_pp": round(t["delta_pp"], 2),
                             "test_ci95_pp": round(t["ci95_pp"], 2), "test_correct": t["correct"],
                             "test_images": len(t["run"].labels)})
            print(f"  budget {b:4.2f} pp -> step {r['step']}, {args.cost} {float(r['rel_' + args.cost]):.3f}, "
                  f"network {float(r['network_speedup']):.3f}x, "
                  f"val {r['val_top1']} %, test {t['top1']:.2f} % ({t['delta_pp']:+.2f} pp)")
        if args.limit:
            continue
        SEARCHED.mkdir(parents=True, exist_ok=True)
        for key, budgets in picked.items():
            assign = dict(zip(CONVS, key))
            s = next(x for x in selected if x["scenario"] == scenario and x["budget_pp"] == budgets[0])
            name = f"{PREFIX}_{scenario}_{str(budgets[0]).replace('.', 'p')}pp.json"
            policy = {"_comment": (f"Greedy search ({scenario}, cost {args.cost}, metric {args.metric}); "
                                   f"selected for val budgets {budgets} pp. val {s['val_top1']} % "
                                   f"({float(s['val_delta_pp']):+.2f} pp), test {s['test_top1']} % "
                                   f"({float(s['test_delta_pp']):+.2f} pp)."),
                      **policy_from(assign)}
            (SEARCHED / name).write_text(json.dumps(policy, indent=2) + "\n")
            append_accuracy([result_row(f"{PREFIX}/{scenario}/{budgets[0]}pp/test", test(assign)["run"], test.base)])
    print(f"{val.calls} val and {test.calls} test evaluations in {(time.time() - t_start) / 60:.1f} min")
    if args.limit:
        print("--limit given: results not written")
        return
    RESULTS.mkdir(exist_ok=True)
    write_csv(RESULTS / f"{PREFIX}_trajectory.csv", trajectory)
    write_csv(RESULTS / f"{PREFIX}_selected.csv", selected)
    meta = {"date": dt.datetime.now().isoformat(timespec="seconds"), "cost": args.cost, "metric": args.metric,
            "scenarios": {s: SCENARIOS[s] for s in args.scenarios}, "budgets_pp": args.budgets,
            "selection": "stop before the first trajectory step whose val drop exceeds the budget",
            "val_images": len(val.base.labels), "test_images": len(test.base.labels),
            "val_fp16_top1": val.base.top1, "test_fp16_top1": test.base.top1,
            "val_evaluations": old_meta.get("val_evaluations", val.calls), "test_evaluations": test.calls,
            "search_minutes": old_meta.get("search_minutes", old_meta.get("minutes"))
            if args.from_trajectory else round((time.time() - t_start) / 60, 1)}
    meta_path.write_text(json.dumps(meta, indent=1) + "\n")
    build_report(meta)
    print(f"wrote results/{PREFIX}_*.{{csv,md,png,svg}} and configs/searched/{PREFIX}_*.json")


if __name__ == "__main__":
    main()
