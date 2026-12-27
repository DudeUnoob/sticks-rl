"""Print a table of every experiment from results.jsonl.

	python experiments/summary.py
"""
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

GOAL = 0.95


def load():
    runs = defaultdict(list)
    for line in Path(__file__).with_name("results.jsonl").open():
        r = json.loads(line)
        runs[r["group"], r["label"]].append(r)
    return {k: sorted(v, key=lambda r: r["seed"]) for k, v in runs.items()}


def moves_to_goal(run, goal=GOAL):
    """First checkpoint from which accuracy stays at the goal or above."""
    reached = None
    for step, acc in run["curve"]:
        reached = (reached or step) if acc >= goal else None
    return reached


def moves_text(runs):
    hits = [moves_to_goal(r) for r in runs]
    if any(h is None for h in hits):
        n = sum(h is not None for h in hits)
        return f"reached in {n} of {len(hits)}"
    return f"{median(hits):,.0f}"


if __name__ == "__main__":
    print(f"{'group':13s} {'setting':24s} runs  weights  accuracy mean (min-max)  perfect  moves to 95%   seconds")
    for (group, label), runs in load().items():
        f = [r["final"] for r in runs]
        print(f"{group:13s} {label:24s} {len(runs):4d} {runs[0]['weights']:8,d}  "
              f"{mean(f):6.1%} ({min(f):.1%}-{max(f):.1%})  {sum(x == 1 for x in f):4d}     "
              f"{moves_text(runs):>16s}  {mean(r['seconds'] for r in runs):7.1f}")
