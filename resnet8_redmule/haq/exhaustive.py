"""Evaluate every paired W4A4/W8A8 policy on the search's validation split.

With ten MAC nodes there are only 1,024 policies, so the full table checks how
close the DDPG search gets to the best policy under the same budget. It uses the
same held-out training images as search.py; test labels are never read.
"""
import argparse
from itertools import product
import json
from pathlib import Path
import time

from cost import NODES
from quant import QuantEvaluator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evaluator = QuantEvaluator(validation_count=args.samples)
    table, start = {}, time.time()
    for i, policy in enumerate(product((4, 8), repeat=len(NODES))):
        table["".join(map(str, policy))] = evaluator.evaluate(policy, limit=args.samples)
        if i % 64 == 63:
            print(f"{i + 1}/1024 {time.time() - start:.0f}s", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"nodes": list(NODES), "samples": args.samples,
                                       "split": "held-out CIFAR-10 training images",
                                       "top1": table}, indent=1) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
