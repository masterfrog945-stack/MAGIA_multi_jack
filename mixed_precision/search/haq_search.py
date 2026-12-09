"""HAQ: Hardware-Aware Automated Quantization with a DDPG agent (Wang et al., CVPR 2019).

    python search/haq_search.py                      # the three runs below (~30-40 min)
    python search/haq_search.py --runs int4-8_at_greedy0.5 --episodes 400
    python search/haq_search.py --report-only

What is kept from HAQ
---------------------
* One episode walks the layers in order and takes TWO actions per layer:
  weight bits, then activation bits (16 steps; conv_0 is fixed, see below).
* Continuous action a in [0, 1] from a DDPG actor, mapped to the i-th allowed
  width: i = min(floor(a * L), L - 1) for L allowed widths.
* State per step: layer index, C_in, C_out, kernel, stride, input size,
  log #params, log MACs, weight-or-activation flag, previous action
  (min-max normalised over the episode table).
* Resource constraint: if the proposed policy exceeds the budget, widths are
  lowered round-robin, layer by layer (weight first, then activation), until
  it fits - HAQ's `_final_action_wall`.
* HAQ keeps the first layer at 8 bits; here conv_0 is fixed to W8A8 (fc is
  outside the search and stays FP16, as in all other experiments).
* Reward = 0.1 x (top-1 - top-1 of FP16), on the val split, given to every
  step of the episode; a moving average of the reward is subtracted inside
  the critic update (as in the AMC/HAQ DDPG code).
* DDPG: actor and critic 300-300 MLPs, lr 1e-4 / 1e-3, tau 0.01, discount 1,
  batch 64, truncated-normal exploration with sigma 0.5 decaying x0.99 per
  episode after the random warm-up episodes.

What differs from the paper: no fine-tuning after quantization (PTQ reward),
cost = BitOPs (MACs x w-bits x a-bits) instead of measured latency/energy,
and the reward is computed on the 5,000-image val split (cached per policy).

Runs (budgets are the exact BitOPs of the greedy picks, so both methods are
compared at the same cost):
  int4-8_at_greedy0.5   widths {4, 8}     budget = greedy 'all', 0.5 pp pick (0.2015)
  int4-8_at_greedy1.0   widths {4, 8}     budget = greedy 'all', 1.0 pp pick (0.1281)
  int2-8_at_greedy1.0   widths {2,...,8}  original HAQ space (not RedMulE-realistic), same budget

The best val policy of each run is evaluated once on the held-out test split.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluate import Evaluator, append_accuracy, compare, result_row     # noqa: E402
from profiling.layer_info import layer_table                             # noqa: E402
from profiling.cycle_model import CycleModel                             # noqa: E402

RESULTS = ROOT / "results"
HAQ_DIR = RESULTS / "haq"
SEARCHED = ROOT / "configs" / "searched"
CONVS = [f"conv_{i}" for i in range(9)]
OPTION_BITS = {"FP16": (16, 16), "FP8": (8, 8), "INT8": (8, 8), "W8A4": (8, 4), "W4A8": (4, 8), "INT4": (4, 4)}
RUNS = {
    "int4-8_at_greedy0.5": {"bits": [4, 8], "greedy": ("all", 0.5)},
    "int4-8_at_greedy1.0": {"bits": [4, 8], "greedy": ("all", 1.0)},
    "int2-8_at_greedy1.0": {"bits": [2, 3, 4, 5, 6, 7, 8], "greedy": ("all", 1.0)},
    # cost = modelled cycles (profiling/cycle_model.py, low-precision activations), budget = the
    # cycle-cost greedy pick; run with: --runs int4-8_cycles_at_greedy0.5
    "int4-8_cycles_at_greedy0.5": {"bits": [4, 8], "greedy": ("all", 0.5), "cost": "cycles",
                                   "greedy_prefix": "greedy_cycles"},
}
DEFAULT_RUNS = ["int4-8_at_greedy0.5", "int4-8_at_greedy1.0", "int2-8_at_greedy1.0"]
FIXED = {"conv_0": (8, 8)}


def prec(bits: int) -> str:
    return "FP16" if bits >= 16 else f"INT{bits}"


def code(wa) -> str:
    return f"{wa[0]}/{wa[1]}"


# --------------------------------------------------------------------------- cost and evaluation
class Cost:
    """kind='bitops': BitOPs of the nine convs relative to all-FP16.
    kind='cycles': modelled cycles of the nine convs relative to measured FP16 (cycle_model.py)."""

    def __init__(self, kind: str = "bitops"):
        self.kind = kind
        self.info = {l["layer"]: l for l in layer_table(ROOT / "models" / "resnet8_fp16.onnx")}
        self.fp16 = sum(self.info[c]["MACs"] * 256 for c in CONVS)
        self.cycles = CycleModel("lowprec")

    def __call__(self, bits: dict) -> float:
        """bits: {layer: (w_bits, a_bits)}"""
        if self.kind == "cycles":
            pol = {c: (prec(w), prec(a)) for c, (w, a) in bits.items()}
            return self.cycles.conv_cycles(pol) / self.cycles.conv_total
        return sum(self.info[c]["MACs"] * bits[c][0] * bits[c][1] for c in CONVS) / self.fp16

    def network_speedup(self, bits: dict) -> float:
        pol = {c: (prec(w), prec(a)) for c, (w, a) in bits.items()}
        return self.cycles.network_fp16 / self.cycles.network_cycles(pol)


class Rewarder:
    """Val top-1 of a policy, cached: the action space is discrete."""

    def __init__(self, ev: Evaluator, split: str, limit: int | None):
        self.ev, self.split, self.limit = ev, split, limit
        self.base = ev.baseline(split, limit)
        self.cache = {}

    def __call__(self, bits: dict) -> dict:
        key = tuple(bits[c] for c in CONVS)
        if key not in self.cache:
            policy = {c: {"weight": prec(w), "activation": prec(a)} for c, (w, a) in bits.items()}
            run = self.ev.run(policy, self.split, self.limit)
            self.cache[key] = {"run": run, "top1": run.top1, **compare(run, self.base)}
        return self.cache[key]


def greedy_reference(scenario: str, budget_pp: float, prefix: str = "greedy"):
    path = RESULTS / f"{prefix}_selected.csv"
    if not path.exists():
        raise FileNotFoundError("Run search/greedy_search.py first: HAQ budgets come from its picks")
    for r in csv.DictReader(path.open()):
        if r["scenario"] == scenario and float(r["budget_pp"]) == budget_pp:
            return {c: OPTION_BITS[r[c]] for c in CONVS}, r
    raise ValueError(f"No greedy pick for {scenario} / {budget_pp} pp")


# --------------------------------------------------------------------------- environment
class QuantEnv:
    def __init__(self, cost: Cost, widths: list[int], budget: float):
        self.cost, self.widths, self.budget = cost, sorted(widths), budget
        self.layers = [c for c in CONVS if c not in FIXED]
        rows = []
        for i, c in enumerate(self.layers):
            l = self.info(c)
            cout, cin, kh, _ = (int(d) for d in l["weight_shape"].split("x"))
            in_hw = int(l["input_shape"].split("x")[-1])
            for is_act in (0, 1):
                rows.append([i, cin, cout, kh, int(l["stride"].split("x")[0]), in_hw,
                             math.log10(l["params"]), math.log10(l["MACs"]), is_act, 0.0])
        t = np.array(rows, dtype=np.float64)
        lo, hi = t[:, :-1].min(0), t[:, :-1].max(0)
        t[:, :-1] = (t[:, :-1] - lo) / np.where(hi > lo, hi - lo, 1)
        self.table = t.astype(np.float32)
        self.steps = len(rows)

    def info(self, c):
        return self.cost.info[c]

    def to_bits(self, actions) -> dict:
        L = len(self.widths)
        idx = [min(int(a * L), L - 1) for a in actions]
        levels = [[idx[2 * i], idx[2 * i + 1]] for i in range(len(self.layers))]
        forced = self._enforce(levels)
        bits = dict(FIXED)
        for c, (wi, ai) in zip(self.layers, levels):
            bits[c] = (self.widths[wi], self.widths[ai])
        return {c: bits[c] for c in CONVS}, forced

    def _bits(self, levels):
        bits = dict(FIXED)
        for c, (wi, ai) in zip(self.layers, levels):
            bits[c] = (self.widths[wi], self.widths[ai])
        return bits

    def _enforce(self, levels) -> int:
        """HAQ's action wall: lower widths round-robin until the budget holds. A step is
        only taken if it lowers the cost (always true for BitOPs; with modelled cycles a
        4-bit activation can cost more than an 8-bit one). Returns -1 if it cannot fit."""
        cuts = 0
        while self.cost(self._bits(levels)) > self.budget + 1e-12:
            progressed = False
            for lv in levels:
                for q in (0, 1):
                    if lv[q] > 0:
                        before = self.cost(self._bits(levels))
                        lv[q] -= 1
                        if self.cost(self._bits(levels)) >= before:
                            lv[q] += 1                       # no saving: undo
                            continue
                        cuts += 1
                        progressed = True
                        if self.cost(self._bits(levels)) <= self.budget + 1e-12:
                            return cuts
            if not progressed:
                return -1
        return cuts


# --------------------------------------------------------------------------- DDPG
class Actor(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n, 300), nn.ReLU(), nn.Linear(300, 300), nn.ReLU(),
                                 nn.Linear(300, 1), nn.Sigmoid())

    def forward(self, s):
        return self.net(s)


class Critic(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.fs, self.fa = nn.Linear(n, 300), nn.Linear(1, 300)
        self.net = nn.Sequential(nn.ReLU(), nn.Linear(300, 300), nn.ReLU(), nn.Linear(300, 1))

    def forward(self, s, a):
        return self.net(self.fs(s) + self.fa(a))


class DDPG:
    def __init__(self, n, seed, lr_a=1e-4, lr_c=1e-3, tau=0.01, batch=64, discount=1.0, alpha=0.5):
        torch.manual_seed(seed)
        self.actor, self.actor_t = Actor(n), Actor(n)
        self.critic, self.critic_t = Critic(n), Critic(n)
        self.actor_t.load_state_dict(self.actor.state_dict())
        self.critic_t.load_state_dict(self.critic.state_dict())
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=lr_a)
        self.opt_c = torch.optim.Adam(self.critic.parameters(), lr=lr_c)
        self.tau, self.batch, self.discount, self.alpha = tau, batch, discount, alpha
        self.memory, self.moving_avg = [], None
        self.rng = np.random.default_rng(seed)

    def act(self, s, sigma):
        with torch.no_grad():
            mu = float(self.actor(torch.from_numpy(s)[None])[0, 0])
        for _ in range(100):                       # truncated normal on [0, 1]
            a = self.rng.normal(mu, sigma)
            if 0.0 <= a <= 1.0:
                return a
        return float(np.clip(mu, 0, 1))

    def remember(self, s, a, r, s2, done):
        self.memory.append((s, a, r, s2, float(done)))

    def update(self):
        if len(self.memory) < self.batch:
            return
        idx = self.rng.integers(0, len(self.memory), self.batch)
        s, a, r, s2, d = (torch.tensor(np.array(x), dtype=torch.float32) for x in zip(*[self.memory[i] for i in idx]))
        a, r, d = a[:, None], r[:, None], d[:, None]
        mean = float(r.mean())
        self.moving_avg = mean if self.moving_avg is None else self.moving_avg + self.alpha * (mean - self.moving_avg)
        r = r - self.moving_avg
        with torch.no_grad():
            target = r + self.discount * (1 - d) * self.critic_t(s2, self.actor_t(s2))
        loss_c = nn.functional.mse_loss(self.critic(s, a), target)
        self.opt_c.zero_grad()
        loss_c.backward()
        self.opt_c.step()
        loss_a = -self.critic(s, self.actor(s)).mean()
        self.opt_a.zero_grad()
        loss_a.backward()
        self.opt_a.step()
        for net, tgt in ((self.actor, self.actor_t), (self.critic, self.critic_t)):
            for p, pt in zip(net.parameters(), tgt.parameters()):
                pt.data.mul_(1 - self.tau).add_(self.tau * p.data)


# --------------------------------------------------------------------------- search
def search(name, spec, cost, rewarder, episodes, warmup, seed):
    ref_bits, ref_row = greedy_reference(*spec["greedy"], spec.get("greedy_prefix", "greedy"))
    # cycle runs: the greedy pick may contain FP8, which has no bit-width equivalent here,
    # so the budget is that pick's own modelled cost from the greedy result file
    budget = float(ref_row["rel_cycles"]) if spec.get("cost") == "cycles" else cost(ref_bits)
    env = QuantEnv(cost, spec["bits"], budget)
    agent = DDPG(env.table.shape[1], seed)
    rng = np.random.default_rng(seed)
    base = rewarder.base.top1
    sigma, best, log = 0.5, None, []
    t0 = time.time()
    print(f"run {name}: widths {spec['bits']}, budget {budget:.5f} {spec.get('cost', 'bitops')} "
          f"(greedy {spec['greedy']}), "
          f"{env.steps} actions per episode", flush=True)
    for ep in range(episodes):
        states, actions, prev = [], [], 0.0
        for t in range(env.steps):
            s = env.table[t].copy()
            s[-1] = prev
            a = float(rng.uniform()) if ep < warmup else agent.act(s, sigma)
            states.append(s)
            actions.append(a)
            prev = a
        bits, forced = env.to_bits(actions)
        out = rewarder(bits)
        reward = 0.1 * (out["top1"] - base) if forced >= 0 else -10.0   # -1: could not meet the budget
        for t in range(env.steps):
            last = t == env.steps - 1
            agent.remember(states[t], actions[t], reward, states[t] if last else states[t + 1], last)
        if ep >= warmup:
            for _ in range(env.steps):
                agent.update()
            sigma *= 0.99
        c = cost(bits)
        if forced >= 0 and (best is None or (out["top1"], -c) > (best["top1"], -best["cost"])):
            best = {"episode": ep, "bits": bits, "top1": out["top1"], "cost": c, "kl": out["kl_vs_fp16"]}
        log.append({"run": name, "episode": ep, "phase": "warmup" if ep < warmup else "ddpg",
                    "sigma": round(sigma, 4), "policy": " ".join(code(bits[c]) for c in CONVS),
                    "forced_cuts": forced, "rel_bitops": round(c, 5), "val_top1": round(out["top1"], 2),
                    "val_delta_pp": round(out["delta_pp"], 2), "kl_vs_fp16": f"{out['kl_vs_fp16']:.4e}",
                    "reward": round(reward, 4), "best_val_top1": round(best["top1"], 2) if best else "",
                    "unique_policies": len(rewarder.cache)})
        if ep % 25 == 0 or ep == episodes - 1:
            bt = f"{best['top1']:6.2f} (ep {best['episode']})" if best else "  none yet"
            print(f"  ep {ep:3d}  sigma {sigma:.3f}  val {out['top1']:6.2f}  best {bt}  "
                  f"cost {c:.4f}  forced {forced:2d}  "
                  f"cache {len(rewarder.cache)}  {time.time() - t0:5.0f} s", flush=True)
    warm_best = max((r for r in log if r["phase"] == "warmup" and r["forced_cuts"] >= 0),
                    key=lambda r: r["val_top1"], default=None)
    return {"name": name, "spec": spec, "budget": budget, "best": best, "log": log, "ref_bits": ref_bits,
            "ref_row": ref_row, "warmup_best_top1": warm_best["val_top1"] if warm_best else None,
            "minutes": round((time.time() - t0) / 60, 1)}


# --------------------------------------------------------------------------- report
def read_csv(path):
    return list(csv.DictReader(path.open())) if path.exists() else []


def build_report():
    summary = read_csv(RESULTS / "haq_summary.csv")
    out = ["# HAQ search (DDPG) on ResNet-8", "",
           "Reward on val (5,000 images), best val policy evaluated once on test (5,000 images). "
           "Cells: weight bits / activation bits (16 = FP16). conv_0 fixed at 8/8, fc FP16. "
           "Budget = exact BitOPs of the greedy pick named in the run.", "",
           "| Run | Method | " + " | ".join(c.replace("conv_", "c") for c in CONVS) +
           " | BitOPs | Cycles | Network speedup | Val top-1 (Δ) | Test top-1 (Δ, 95 % CI) |",
           "|---|---|" + "---|" * len(CONVS) + "---:|---:|---:|---:|---:|"]
    for r in summary:
        for method in ("haq", "greedy"):
            cells = r[f"{method}_policy"].split()
            out.append(f"| {r['run']} | {method} | " + " | ".join(cells) +
                       f" | {float(r[f'{method}_bitops']):.4f} | {float(r[f'{method}_cycles_rel']):.3f} | "
                       f"{float(r[f'{method}_network_speedup']):.3f}x | {r[f'{method}_val_top1']} "
                       f"({float(r[f'{method}_val_delta_pp']):+.2f}) | {r[f'{method}_test_top1']} "
                       f"({float(r[f'{method}_test_delta_pp']):+.2f}, ±{r[f'{method}_test_ci95_pp']}) |")
    out += ["", "| Run | Episodes | Warm-up | Unique policies evaluated | Best found at episode | "
                "Best val after warm-up only | Minutes |", "|---|---:|---:|---:|---:|---:|---:|"]
    for r in summary:
        out.append(f"| {r['run']} | {r['episodes']} | {r['warmup']} | {r['unique_policies']} | "
                   f"{r['best_episode']} | {r['warmup_best_val_top1']} | {r['minutes']} |")
    (RESULTS / "haq_search.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    if summary:
        plot(summary)


def plot(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid, surface, blue, orange = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb", "#2a78d6", "#eb6834"
    fig, axes = plt.subplots(1, len(summary), figsize=(4.0 * len(summary), 4.3), dpi=150, sharey=True, squeeze=False)
    fig.patch.set_facecolor(surface)
    lo = 82.0
    for ax, r in zip(axes[0], summary):
        log = read_csv(HAQ_DIR / f"{r['run']}_episodes.csv")
        ep = [int(x["episode"]) for x in log]
        val = [float(x["val_top1"]) for x in log]
        best = [float(x["best_val_top1"]) if x["best_val_top1"] else float("nan") for x in log]
        warm = int(r["warmup"])
        ax.set_facecolor(surface)
        ax.axvspan(-0.5, warm - 0.5, color=grid, alpha=0.5, zorder=0, linewidth=0)
        ax.scatter(ep, [max(v, lo + 0.05) for v in val], s=6, color=blue, alpha=0.35, linewidths=0, zorder=2)
        ax.plot(ep, best, color=blue, linewidth=2, zorder=3, label="HAQ best so far")
        g = float(r["greedy_val_top1"])
        ax.axhline(g, color=orange, linewidth=1.6, linestyle=(0, (4, 3)), zorder=2, label="greedy, same BitOPs")
        base = float(r["fp16_val_top1"])
        ax.axhline(base, color=ink2, linewidth=0.8, zorder=1)
        ax.text(len(ep) - 1, base + 0.06, f"all-FP16 {base:.2f}", ha="right", va="bottom", fontsize=7.5, color=ink2)
        ax.text(warm / 2, base + 0.42, "random warm-up", ha="center", va="center", fontsize=7.5, color=ink2)
        ax.set_ylim(lo, base + 0.7)
        ax.set_xlim(-0.5, len(ep) - 0.5)
        widths = "INT4 / INT8" if r["widths"] == "4,8" else "INT2 ... INT8"
        unit = "cycles" if r.get("cost_kind") == "cycles" else "BitOPs"
        ax.set_title(f"{widths}, {unit} ≤ {float(r['budget']):.3f}", color=ink, fontsize=9.5, loc="left")
        ax.grid(color=grid, linewidth=0.8, zorder=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(colors=ink2, labelsize=8)
        ax.set_xlabel("Episode", color=ink2, fontsize=8.5)
    axes[0][0].set_ylabel("Top-1 on val, % (dots: each episode; clipped at the bottom)", color=ink2, fontsize=8.5)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False, fontsize=8.5, labelcolor=ink,
               bbox_to_anchor=(0.995, 0.995))
    fig.suptitle("HAQ (DDPG) search on ResNet-8: val top-1 per episode", color=ink, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    for ext in ("png", "svg"):
        fig.savefig(RESULTS / f"haq_search.{ext}", facecolor=surface)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=DEFAULT_RUNS, choices=list(RUNS))
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=50, help="random episodes before the agent acts")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--limit", type=int, help="first N images only (smoke test; nothing saved)")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    if args.report_only:
        build_report()
        return

    ev = Evaluator()
    costs = {"bitops": Cost("bitops"), "cycles": Cost("cycles")}
    val = Rewarder(ev, "val", args.limit)
    test = Rewarder(ev, "test", args.limit)
    summary = read_csv(RESULTS / "haq_summary.csv") if not args.limit else []
    for r in summary:                                     # rows written before the cycle model existed
        r.setdefault("cost_kind", "bitops")
        for method in ("haq", "greedy"):
            if not r.get(f"{method}_network_speedup") and "/" in r[f"{method}_policy"].split()[0]:
                bits = dict(zip(CONVS, (tuple(int(v) for v in x.split("/")) for x in r[f"{method}_policy"].split())))
                r[f"{method}_cycles_rel"] = round(costs["cycles"](bits), 5)
                r[f"{method}_network_speedup"] = round(costs["cycles"].network_speedup(bits), 4)
    for name in args.runs:
        kind = RUNS[name].get("cost", "bitops")
        cost = costs[kind]
        res = search(name, RUNS[name], cost, val, args.episodes, args.warmup, args.seed)
        b = res["best"]
        if b is None:
            print(f"  {name}: no proposal met the budget in {args.episodes} episodes; nothing to evaluate. "
                  "(With a cost that does not fall with bit width, HAQ's lower-only budget rule can get stuck.)")
            if not args.limit:
                HAQ_DIR.mkdir(parents=True, exist_ok=True)
                with (HAQ_DIR / f"{name}_episodes.csv").open("w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(res["log"][0]))
                    w.writeheader()
                    w.writerows(res["log"])
            continue
        haq_t = test(b["bits"])
        ref_t = ref_v = None if kind == "cycles" else None
        if kind != "cycles":
            ref_t, ref_v = test(res["ref_bits"]), val(res["ref_bits"])
        row = {"run": name, "cost_kind": kind, "widths": ",".join(map(str, RUNS[name]["bits"])),
               "budget": round(res["budget"], 5),
               "episodes": args.episodes, "warmup": args.warmup, "seed": args.seed,
               "unique_policies": len({r["policy"] for r in res["log"]}), "best_episode": b["episode"],
               "warmup_best_val_top1": res["warmup_best_top1"], "minutes": res["minutes"],
               "fp16_val_top1": round(val.base.top1, 2), "fp16_test_top1": round(test.base.top1, 2)}
        for method, bits, v, t in (("haq", b["bits"], val(b["bits"]), haq_t),
                                   ("greedy", res["ref_bits"], ref_v, ref_t)):
            if method == "greedy" and kind == "cycles":
                g = res["ref_row"]                   # numbers of the actual pick (it may use FP8)
                row.update({"greedy_policy": " ".join(g[c] for c in CONVS),
                            "greedy_bitops": float(g["rel_bitops"]), "greedy_cycles_rel": float(g["rel_cycles"]),
                            "greedy_network_speedup": float(g["network_speedup"]),
                            "greedy_val_top1": float(g["val_top1"]), "greedy_val_delta_pp": float(g["val_delta_pp"]),
                            "greedy_test_top1": float(g["test_top1"]), "greedy_test_delta_pp": float(g["test_delta_pp"]),
                            "greedy_test_ci95_pp": float(g["test_ci95_pp"])})
                continue
            row.update({f"{method}_policy": " ".join(code(bits[c]) for c in CONVS),
                        f"{method}_bitops": round(costs["bitops"](bits), 5),
                        f"{method}_cycles_rel": round(costs["cycles"](bits), 5),
                        f"{method}_network_speedup": round(costs["cycles"].network_speedup(bits), 4),
                        f"{method}_val_top1": round(v["top1"], 2), f"{method}_val_delta_pp": round(v["delta_pp"], 2),
                        f"{method}_test_top1": round(t["top1"], 2), f"{method}_test_delta_pp": round(t["delta_pp"], 2),
                        f"{method}_test_ci95_pp": round(t["ci95_pp"], 2)})
        print(f"  best HAQ: {row['haq_policy']}  BitOPs {row['haq_bitops']:.4f}  "
              f"network {row['haq_network_speedup']:.3f}x  val {row['haq_val_top1']} "
              f"({row['haq_val_delta_pp']:+}), test {row['haq_test_top1']} ({row['haq_test_delta_pp']:+})")
        print(f"  greedy  : {row['greedy_policy']}  BitOPs {row['greedy_bitops']:.4f}  "
              f"network {row['greedy_network_speedup']:.3f}x  val {row['greedy_val_top1']} "
              f"({row['greedy_val_delta_pp']:+}), test {row['greedy_test_top1']} ({row['greedy_test_delta_pp']:+})",
              flush=True)
        if args.limit:
            continue
        HAQ_DIR.mkdir(parents=True, exist_ok=True)
        with (HAQ_DIR / f"{name}_episodes.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(res["log"][0]))
            w.writeheader()
            w.writerows(res["log"])
        summary = [r for r in summary if r["run"] != name] + [row]
        with (RESULTS / "haq_summary.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            w.writeheader()
            w.writerows(summary)
        SEARCHED.mkdir(parents=True, exist_ok=True)
        policy = {"_comment": (f"HAQ/DDPG {name}, {args.episodes} episodes, seed {args.seed}; best val episode "
                               f"{b['episode']}. BitOPs {row['haq_bitops']}, val {row['haq_val_top1']} % "
                               f"({row['haq_val_delta_pp']:+.2f} pp), test {row['haq_test_top1']} % "
                               f"({row['haq_test_delta_pp']:+.2f} pp).")}
        policy.update({c: {"weight": prec(w), "activation": prec(a)} for c, (w, a) in b["bits"].items()})
        (SEARCHED / f"haq_{name}.json").write_text(json.dumps(policy, indent=2) + "\n")
        append_accuracy([result_row(f"haq/{name}/test", haq_t["run"], test.base)])
        build_report()
    if args.limit:
        print("--limit given: results not written")
    else:
        (RESULTS / "haq_search_meta.json").write_text(json.dumps(
            {"date": dt.datetime.now().isoformat(timespec="seconds"), "episodes": args.episodes,
             "warmup": args.warmup, "seed": args.seed, "runs": {n: RUNS[n] for n in args.runs},
             "fixed_layers": {k: list(v) for k, v in FIXED.items()}, "reward": "0.1 * (val top-1 - FP16 val top-1)",
             "cost": "BitOPs of the nine convs relative to all-FP16"}, indent=1) + "\n")
        print("wrote results/haq_*.{csv,md,png,svg}, results/haq/*_episodes.csv, configs/searched/haq_*.json")


if __name__ == "__main__":
    main()
