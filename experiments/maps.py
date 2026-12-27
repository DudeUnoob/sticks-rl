"""Record which positions each agent gets wrong as it trains.
Writes maps.json, which the website and the learning map use. Takes about a minute.

	python experiments/maps.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from sticks import Solution, Sticks, train_dqn, train_tabular

STEPS = [250, 500, 750, 1000, 1500, 2000, 2500, 3000, 4000, 5000, 6000, 7000, 8000, 10_000, 12_000,
         14_000, 16_000, 18_000, 20_000, 22_500, 25_000, 30_000, 40_000, 60_000]
game = Sticks()
sol = Solution(game)
tricky = set(sol.test_states.tolist())
agents = {
    "Q-table": lambda **kw: train_tabular(game, **kw),
    "First DQN": lambda **kw: train_dqn(game, **kw),
    "Tuned DQN": lambda **kw: train_dqn(game, target_every=50, **kw),
}


def row(q):
    """One character for each live position: x = mistake, o = right, . = no wrong move exists."""
    best = q.argmax(1)
    return "".join("." if s not in tricky else "o" if sol.good[s, best[s]] else "x"
                   for s in game.live_states)


if __name__ == "__main__":
    out = {}
    for name, train in agents.items():
        out[name] = []
        train(seed=0, checkpoints=STEPS, on_checkpoint=lambda t, q: out[name].append(row(q)))
        print(name, [r.count("x") for r in out[name]])
    value = "".join("LDW"[sol.value[s] + 1] for s in game.live_states)
    (HERE / "maps.json").write_text(json.dumps(dict(steps=STEPS, value=value, agents=out), indent=1))
