"""Run the experiment grid. Each finished run adds one line to results.jsonl,
so you can stop the script and start it again without losing work.

	python experiments/run.py                 # everything
	python experiments/run.py --only width    # one group
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from networks import build, count_weights
from sticks import Rules, Solution, Sticks, accuracy, conversion, train_dqn, train_tabular

OUT = Path(__file__).with_name("results.jsonl")
SEEDS = range(5)
STEPS, BIG_STEPS = 60_000, 200_000
BASE = dict(agent="dqn", arch="mlp", width=128, depth=2, fingers=5, steps=STEPS)


def grid():
    """(group, label, settings) for every configuration."""
    yield "baseline", "Q-table", dict(BASE, agent="table")
    yield "baseline", "DQN", BASE
    for w in (4, 8, 16, 32, 64, 256, 512):
        yield "width", f"{w}", dict(BASE, width=w)
    for d in (0, 1, 3, 4):
        yield "depth", f"{d}", dict(BASE, depth=d)
    yield "architecture", "Dueling", dict(BASE, arch="dueling")
    yield "architecture", "Residual", dict(BASE, arch="residual")
    yield "architecture", "Attention", dict(BASE, arch="attention", width=32)
    yield "architecture", "Raw counts", dict(BASE, arch="raw")
    yield "architecture", "Lookup", dict(BASE, arch="lookup")
    yield "training", "No target network", dict(BASE, train=dict(target_every=1))
    yield "training", "No double DQN", dict(BASE, train=dict(double=False))
    yield "training", "Update every move", dict(BASE, train=dict(update_every=1, target_every=1000))
    yield "training", "Update every 16 moves", dict(BASE, train=dict(update_every=16, target_every=62))
    for f in (5, 7, 9, 11):
        yield "game size", f"Q-table, {f} fingers", dict(BASE, agent="table", fingers=f, steps=BIG_STEPS)
        yield "game size", f"DQN, {f} fingers", dict(BASE, fingers=f, steps=BIG_STEPS)
    # Follow-up: the target network turned out to set the pace.
    for n in (10, 50, 1000):
        yield "target refresh", f"{n}", dict(BASE, train=dict(target_every=n))
    yield "tuned", "Q-table, full step", dict(BASE, agent="table", train=dict(alpha=1.0))
    yield "tuned", "Lookup, no target network", dict(BASE, arch="lookup", train=dict(target_every=1))
    for f in (5, 7, 9, 11):
        big = dict(BASE, fingers=f, steps=BIG_STEPS)
        yield "tuned game size", f"Q-table, {f} fingers", dict(big, agent="table", train=dict(alpha=1.0))
        yield "tuned game size", f"DQN, {f} fingers", dict(big, train=dict(target_every=1))


def checkpoints(steps):
    marks = {250, 500, 1000, 1500, 2000, 3000, 4000, 6000, 8000}
    marks |= set(range(10_000, steps + 1, 2_500 if steps <= 60_000 else 10_000))
    return sorted(marks)


def one(job):
    group, label, cfg, seed = job
    game = Sticks(Rules(fingers=cfg["fingers"]))
    sol = Solution(game)
    curve = []
    kw = dict(steps=cfg["steps"], seed=seed, checkpoints=checkpoints(cfg["steps"]),
              on_checkpoint=lambda t, q: curve.append([t, round(accuracy(sol, q), 4)]))
    weights = int(game.legal.sum())
    start = time.perf_counter()
    if cfg["agent"] == "table":
        q = train_tabular(game, **kw, **cfg.get("train", {}))
    else:
        net = build(cfg["arch"], cfg["width"], cfg["depth"])
        weights = count_weights(net, game)
        q = train_dqn(game, make_net=net, **kw, **cfg.get("train", {}))
    seconds = time.perf_counter() - start
    return dict(group=group, label=label, seed=seed, **cfg, weights=weights,
                seconds=round(seconds, 2), curve=curve, final=round(accuracy(sol, q), 4),
                wins_converted=round(conversion(sol, q), 4))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", help="run one group: baseline, width, depth, architecture, training, 'game size', 'target refresh', tuned, 'tuned game size'")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    done = set()
    if OUT.exists():
        done = {(r["group"], r["label"], r["seed"]) for r in map(json.loads, OUT.open())}
    jobs = [(g, l, c, s) for s in SEEDS for g, l, c in grid()
            if (g, l, s) not in done and args.only in (None, g)]
    print(len(jobs), "runs to do")
    with Pool(args.workers) as pool, OUT.open("a") as f:
        for r in pool.imap_unordered(one, jobs):
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"{r['group']:13s} {r['label']:24s} seed {r['seed']}  {r['final']:.1%}  {r['seconds']}s", flush=True)
