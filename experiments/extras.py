"""Three follow-up experiments. Writes extras.json. Takes about ten minutes.

	python experiments/extras.py
"""
import json
import random
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sticks import (Rules, SelfPlay, Solution, Sticks, accuracy, greedy, linear, masked, match,
                    np, perfect_player, random_player, train_dqn, train_tabular)

SEEDS = range(5)


def house_rules():
    """Train under one house rule, then grade the same moves under the other."""
    games = {"wrap": Sticks(), "no wrap": Sticks(Rules(overflow=False))}
    sols = {k: Solution(g) for k, g in games.items()}
    out = {}
    for learned, g in games.items():
        for name, train in (("table", train_tabular), ("network", lambda g, seed: train_dqn(g, seed=seed, target_every=50))):
            qs = [train(g, seed=s) for s in SEEDS]
            for graded, sol in sols.items():
                out[f"{name}, learned {learned}, graded {graded}"] = [round(accuracy(sol, q), 4) for q in qs]
    return out


def train_against_random(game, seed, steps=60_000, alpha=0.1, gamma=0.95):
    """The table learns only its own moves. A random player answers each one."""
    rng = random.Random(seed)
    env = SelfPlay(game, rng)
    legal = env.legal_actions
    q = [[0.0] * game.n_actions for _ in range(game.n_states)]
    for t in range(1, steps + 1):
        s, a, mid, won = env.step(q.__getitem__, linear(t, steps))
        if won:
            target = 1.0
        else:
            env.s = mid
            _, _, nxt, lost = env.step(q.__getitem__, 1.0)
            target = -1.0 if lost else gamma * max(q[nxt][b] for b in legal[nxt])
        q[s][a] += alpha * (target - q[s][a])
    return masked(game, np.array(q))


def weak_teacher():
    game = Sticks()
    sol = Solution(game)
    out = {}
    for name, train in (("learned from itself", train_tabular), ("learned from a random player", train_against_random)):
        qs = [train(game, seed=s) for s in SEEDS]
        out[name] = dict(accuracy=[round(accuracy(sol, q), 4) for q in qs],
                         vs_random=[match(game, greedy(q), random_player(game), 2000) for q in qs],
                         vs_perfect=[match(game, greedy(q), perfect_player(sol), 400) for q in qs])
    return out


def long_run(job):
    agent, steps, seed = job
    game = Sticks(Rules(fingers=11))
    sol = Solution(game)
    q = (train_tabular(game, steps=steps, seed=seed) if agent == "table"
         else train_dqn(game, steps=steps, seed=seed, target_every=1))
    wrong = int((~sol.good[sol.test_states, q[sol.test_states].argmax(1)]).sum())
    return [agent, steps, seed, round(accuracy(sol, q), 4), wrong, len(sol.test_states)]


if __name__ == "__main__":
    out = dict(house_rules=house_rules(), weak_teacher=weak_teacher())
    print(json.dumps(out, indent=1), flush=True)
    jobs = [("network", 600_000, s) for s in range(4)] + [("table", n, s) for n in (600_000, 2_000_000) for s in SEEDS]
    with Pool(2) as pool:
        out["long_run"] = []
        for r in pool.imap(long_run, jobs):
            out["long_run"].append(r)
            print(r, flush=True)
    Path(__file__).with_name("extras.json").write_text(json.dumps(out, indent=1))
