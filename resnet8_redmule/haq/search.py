"""Hardware-budgeted layer-wise PTQ search with a NumPy DDPG actor and critic.

Actions are normalized then mapped to the paired W4A4/W8A8 formats that
the firmware can execute. The mask admits only prefixes that have a legal,
in-budget completion. Accuracy rewards come from actual quantized inference
on a deterministic training-validation subset; test labels are never read.
"""
import argparse
from collections import deque
from copy import deepcopy
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import tempfile

import blas_threads  # noqa: F401  (pins BLAS threads before NumPy loads)
import numpy as np

from cost import MODEL_HASH, MODES, NODES, load_cost


class Network:
    """Two-layer tanh MLP, a scalar output and Adam updates."""

    def __init__(self, inputs, hidden, rng, bounded):
        self.bounded = bounded
        self.parameters = [rng.normal(0, 1 / np.sqrt(inputs), size=(inputs, hidden)),
                           np.zeros(hidden), rng.normal(0, 0.03, size=(hidden, 1)), np.zeros(1)]
        self.mean = [np.zeros_like(p) for p in self.parameters]
        self.variance = [np.zeros_like(p) for p in self.parameters]
        self.steps = 0

    def forward(self, x):
        w, b, v, c = self.parameters
        h = np.tanh(x @ w + b)
        y = h @ v + c
        if self.bounded:
            y = (np.tanh(y) + 1) / 2
        return y, (x, h, y)

    def backward(self, cache, derivative):
        x, h, y = cache
        w, _, v, _ = self.parameters
        if self.bounded:
            derivative = derivative * (2 * y * (1 - y))
        dh = (derivative @ v.T) * (1 - h * h)
        gradients = [x.T @ dh, dh.sum(axis=0), h.T @ derivative, derivative.sum(axis=0)]
        return dh @ w.T, gradients

    def update(self, gradients, rate):
        self.steps += 1
        for p, m, v, g in zip(self.parameters, self.mean, self.variance, gradients):
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g * g
            p -= rate * (m / (1 - 0.9 ** self.steps)) / (np.sqrt(v / (1 - 0.999 ** self.steps)) + 1e-8)

    def track(self, online, tau=0.02):
        for target, source in zip(self.parameters, online.parameters):
            target += tau * (source - target)


class Agent:
    def __init__(self, inputs, rng):
        self.rng = rng
        self.actor = Network(inputs, 48, rng, bounded=True)
        self.critic = Network(inputs + 1, 64, rng, bounded=False)
        self.target_actor = deepcopy(self.actor)
        self.target_critic = deepcopy(self.critic)
        self.replay = deque(maxlen=12_000)
        self.updates = 0

    def fit(self):
        size = 32
        if len(self.replay) < size:
            return
        batch = [self.replay[i] for i in self.rng.choice(len(self.replay), size, replace=False)]
        states, actions, rewards, next_states, dones = map(np.array, zip(*batch))
        next_actions, _ = self.target_actor.forward(next_states)
        # The final two state entries are the minimum/maximum legal action.
        next_actions = np.clip(next_actions, next_states[:, -2:-1], next_states[:, -1:])
        qnext, _ = self.target_critic.forward(np.column_stack((next_states, next_actions)))
        targets = rewards[:, None] + (1 - dones[:, None]) * qnext
        predicted, cache = self.critic.forward(np.column_stack((states, actions)))
        _, gradients = self.critic.backward(cache, 2 * (predicted - targets) / size)
        self.critic.update(gradients, 0.001)
        proposed, cache_actor = self.actor.forward(states)
        legal = np.clip(proposed, states[:, -2:-1], states[:, -1:])
        _, cache_critic = self.critic.forward(np.column_stack((states, legal)))
        # Gradient descent on -Q increases the deterministic actor's Q value.
        input_gradient, _ = self.critic.backward(cache_critic, -np.ones((size, 1)) / size)
        adjustable = states[:, -1:] > states[:, -2:-1]
        _, gradients = self.actor.backward(cache_actor, input_gradient[:, -1:] * adjustable)
        self.actor.update(gradients, 0.0003)
        self.target_actor.track(self.actor)
        self.target_critic.track(self.critic)
        self.updates += 1


class Budget:
    def __init__(self, cost, limit):
        self.cost = cost
        self.limit = limit
        self.prefix = {}
        for policy in product(MODES, repeat=len(NODES)):
            resource = cost(policy)
            if resource <= limit:
                for i in range(len(policy) + 1):
                    prefix = policy[:i]
                    self.prefix[prefix] = min(resource, self.prefix.get(prefix, resource))
        if not self.prefix:
            raise ValueError("The resource budget admits no policy")

    def state(self, prefix):
        i = len(prefix)
        node = min(i, len(NODES) - 1)
        m, k = self.cost.shapes[node]
        lower = self.cost.layers[node][4] / max(self.limit, 1)
        upper = self.cost.layers[node][8] / max(self.limit, 1)
        remaining = (self.limit - self.prefix[prefix]) / max(self.limit, 1)
        history = np.zeros(len(NODES))
        history[:i] = [-1 if b == 4 else 1 for b in prefix]
        can4 = prefix + (4,) in self.prefix
        can8 = prefix + (8,) in self.prefix
        low = int(can8 and not can4)
        high = int(can8)
        return np.r_[i / len(NODES), np.log2(m + 1) / 10, np.log2(k + 1) / 10,
                     lower, upper, remaining, history, low, high]

    def step(self, prefix, action):
        if prefix + (4,) not in self.prefix:
            action = 1.0
        elif prefix + (8,) not in self.prefix:
            action = 0.0
        mode = 8 if action >= 0.5 else 4
        return prefix + (mode,), action


def rank(policies, scores, cost):
    return sorted(policies, key=lambda p: (-scores[p], cost(p), p))


def run(evaluator, cost, budget, args):
    rng = np.random.default_rng(args.seed)
    env = Budget(cost, budget)
    agent = Agent(len(env.state(())), rng)
    scores = {}
    history = []
    baseline = evaluator.evaluate((4,) * len(NODES), limit=args.search_samples)
    for episode in range(args.episodes):
        prefix, trajectory = (), []
        while len(prefix) < len(NODES):
            state = env.state(prefix)
            if episode == 0:
                action = 0.0
            elif episode < args.warmup:
                action = rng.uniform()
            else:
                mean = agent.actor.forward(state[None])[0].item()
                noise = max(0.12, 0.5 * (1 - episode / args.episodes))
                action = np.clip(mean + rng.normal(0, noise), 0, 1)
            prefix, action = env.step(prefix, action)
            trajectory.append((state, action, env.state(prefix)))
        if prefix not in scores:
            scores[prefix] = float(evaluator.evaluate(prefix, limit=args.search_samples))
        if not (0 <= scores[prefix] <= 1):
            raise ValueError("Unexpected validation accuracy")
        reward = 10 * (scores[prefix] - baseline)
        for i, (state, action, next_state) in enumerate(trajectory):
            done = i == len(trajectory) - 1
            agent.replay.append((state, action, reward if done else 0.0, next_state, done))
        for _ in trajectory:
            agent.fit()
        history.append({"episode": episode + 1, "policy": list(prefix), "top1": scores[prefix],
                        "cost": cost(prefix)})
        print(f"episode={episode+1} policy={''.join(map(str, prefix))} "
              f"validation={scores[prefix]:.4f} cost={cost(prefix)}", flush=True)
    candidates = rank(scores, scores, cost)[:args.finalists]
    final = {p: float(evaluator.evaluate(p, limit=args.validation_samples)) for p in candidates}
    winner = rank(candidates, final, cost)[0]
    def indices_hash(indices):
        return sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()
    return {
        "model_sha256": MODEL_HASH, "nodes": list(NODES), "policy": list(winner),
        "policy_by_node": {str(n): {"w_bits": b, "a_bits": b} for n, b in zip(NODES, winner)},
        "resource": cost(winner), "resource_budget": budget, "cost_model": cost.metadata,
        "validation": {"split": "held-out CIFAR-10 training images", "samples": args.validation_samples,
                       "top1": final[winner], "indices_sha256": indices_hash(evaluator.validation_indices[:args.validation_samples])},
        "search": {"method": "DDPG, layer-wise paired W4A4/W8A8, constrained prefixes, PTQ",
                   "quantization": "Frozen calibration bank during policy evaluation; no gradient fine-tuning.",
                   "seed": args.seed, "episodes": args.episodes, "warmup": args.warmup,
                   "actor_critic_updates": agent.updates, "feasible_policies": sum(len(x) == len(NODES) for x in env.prefix),
                   "unique_evaluated": len(scores), "samples_per_policy": args.search_samples,
                   "validation_indices_sha256": indices_hash(evaluator.validation_indices[:args.search_samples]),
                   "calibration_indices_sha256": indices_hash(evaluator.calibration_indices),
                   "calibration_samples": len(evaluator.calibration_indices),
                   "finalists": [{"policy": list(p), "top1": final[p], "cost": cost(p)} for p in rank(candidates, final, cost)],
                   "history": history},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--latency-table", type=Path, help="Measured per-node timing JSON, see cost.py")
    parser.add_argument("--budget", type=float, help="Absolute weight bytes (or predicted cycles with a latency LUT)")
    parser.add_argument("--episodes", type=int, default=80)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--calibration-samples", type=int, default=1000)
    parser.add_argument("--search-samples", type=int, default=100)
    parser.add_argument("--validation-samples", type=int, default=1000)
    parser.add_argument("--finalists", type=int, default=4)
    args = parser.parse_args()
    if (args.episodes < 4 or not 1 <= args.warmup < args.episodes or args.finalists < 1
            or not 1 <= args.search_samples <= args.validation_samples <= 1000
            or not 1 <= args.calibration_samples <= 1000):
        parser.error("Invalid episode, warmup, shortlist or sample counts")
    cost = load_cost(args.latency_table)
    budget = args.budget if args.budget is not None else 0.75 * cost((8,) * len(NODES))
    if not np.isfinite(budget) or budget < 0:
        parser.error("Budget must be finite and nonnegative")
    # Check feasibility before opening image data or calibrating.
    Budget(cost, budget)
    from quant import QuantEvaluator
    evaluator = QuantEvaluator(calibration_count=args.calibration_samples, validation_count=args.validation_samples)
    result = run(evaluator, cost, budget, args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=args.output.parent, delete=False, encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    Path(f.name).replace(args.output)
    print(f"selected={result['policy']} resource={result['resource']} validation={result['validation']['top1']:.4f}")


if __name__ == "__main__":
    main()
