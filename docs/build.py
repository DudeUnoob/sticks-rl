"""Rebuild docs/index.html from docs/template.html.

Trains the opponents, reads the learning curves from experiments/results.jsonl,
and writes everything into one HTML file. Takes about four minutes on a CPU.

	python docs/build.py
"""
import json
import sys
from pathlib import Path
from statistics import mean

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "experiments")]
from networks import build
from sticks import Solution, Sticks, accuracy, greedy, match, perfect_player, random_player, train_dqn, train_tabular
from summary import load

SNAPSHOTS = [1000, 5000, 60_000]
game = Sticks()
sol = Solution(game)
legal = np.argwhere(game.legal)
opponents = {
    "t": lambda **kw: train_tabular(game, **kw),
    "d": lambda **kw: train_dqn(game, **kw),
    "f": lambda **kw: train_dqn(game, target_every=50, **kw),
    "s": lambda **kw: train_dqn(game, make_net=build("mlp", 8, 2), **kw),
    "a": lambda **kw: train_dqn(game, make_net=build("attention", 32, 2), **kw),
}


def snapshots(name):
    out = []

    def save(step, q):
        r = np.where(game.legal, np.round(q, 6), -np.inf)
        assert (r.argmax(1) == q.argmax(1)).all(), "rounding changed a move"
        out.append(dict(n=step, q=[float(r[s, a]) for s, a in legal]))
        print(name, step, f"accuracy {accuracy(sol, q):.1%}",
              "vs random", match(game, greedy(q), random_player(game), 2000),
              "vs perfect", match(game, greedy(q), perfect_player(sol), 200))

    opponents[name](seed=0, checkpoints=SNAPSHOTS, on_checkpoint=save)
    return out


def curve(key):
    runs = [r["curve"] for r in load()[key]]
    return [[step, round(mean(r[i][1] for r in runs), 3)] for i, (step, _) in enumerate(runs[0])]


data = dict(
    q={name: snapshots(name) for name in opponents},
    val="".join("LDW"[v + 1] for v in sol.value),
    curves=dict(table=curve(("baseline", "Q-table")), slow=curve(("baseline", "DQN")),
                fast=curve(("target refresh", "50"))))
html = (HERE / "template.html").read_text()
(HERE / "index.html").write_text(html.replace("/*DATA*/", json.dumps(data, separators=(",", ":")), 1))
