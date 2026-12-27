"""Sticks (a.k.a. Chopsticks): rules, exact solver, tabular Q-learning and DQN.

House rules
-----------
* Each player starts with one finger up on each hand.
* Attack: tap an opponent's live hand with one of your live hands; the tapped
  hand gains your finger count.
* Overflow: totals above five wrap around (4 + 3 = 7 -> 2). Exactly five is out.
  Set Rules(overflow=False) to make five *or more* knock the hand out.
* Split: instead of attacking, move fingers between your own hands. A split may
  revive a dead hand or empty a live one, but a plain left/right swap is not a move.
* You win when both of your opponent's hands are out.
* Rules(fingers=7) plays a larger game where seven, not five, is out.

Run `python sticks.py` to train both agents and print a report.
"""
from __future__ import annotations

import argparse
import random
from dataclasses import dataclass

import numpy as np

# --------------------------------------------------------------------------
# Game
# --------------------------------------------------------------------------
ATTACK_NAMES = ["high hand taps high", "high hand taps low",
                "low hand taps high", "low hand taps low"]


def pair(x: int, y: int) -> tuple[int, int]:
    return (x, y) if x >= y else (y, x)


@dataclass(frozen=True)
class Rules:
    overflow: bool = True
    splits: bool = True
    fingers: int = 5  # the count that puts a hand out

    def add(self, fingers: int, tap: int) -> int:
        total = fingers + tap
        if self.overflow:
            return total % self.fingers
        return 0 if total >= self.fingers else total


class Sticks:
    """The whole game as lookup tables.

    next_state[s, a] is the position the *opponent* faces after action a,
    or -1 if a is illegal. wins[s, a] marks moves that end the game.
    """

    def __init__(self, rules: Rules = Rules()):
        self.rules = rules
        n = rules.fingers
        # Left and right are interchangeable, so hands are stored high-to-low.
        self.pairs = [(h, l) for h in range(n) for l in range(h + 1)]
        self.pair_id = {p: i for i, p in enumerate(self.pairs)}
        self.n_states = len(self.pairs) ** 2
        self.n_actions = 4 + n - 1  # four taps, then splits to high = 1..n-1
        self.action_names = ATTACK_NAMES + [f"split to high={h}" for h in range(1, n)]
        self.start = self.encode((1, 1), (1, 1))

        self.next_state = np.full((self.n_states, self.n_actions), -1, dtype=np.int64)
        self.wins = np.zeros((self.n_states, self.n_actions), dtype=bool)
        for s in range(self.n_states):
            me, opp = self.decode(s)
            if me == (0, 0) or opp == (0, 0):
                continue  # game already over
            for a in range(self.n_actions):
                result = self._apply(me, opp, a)
                if result is not None:
                    me2, opp2 = result
                    self.next_state[s, a] = self.encode(opp2, me2)
                    self.wins[s, a] = opp2 == (0, 0)
        self.legal = self.next_state >= 0
        self.live_states = np.flatnonzero(self.legal.any(axis=1))

    def encode(self, me, opp) -> int:
        """State id. Always written from the point of view of the player to move."""
        return self.pair_id[pair(*me)] * len(self.pairs) + self.pair_id[pair(*opp)]

    def decode(self, s: int):
        return self.pairs[s // len(self.pairs)], self.pairs[s % len(self.pairs)]

    def _apply(self, me, opp, a):
        if a < 4:  # attack
            mine, target = a // 2, a % 2
            if me[mine] == 0 or opp[target] == 0:
                return None
            # Equal hands make two actions identical; keep only the first.
            if (mine == 1 and me[0] == me[1]) or (target == 1 and opp[0] == opp[1]):
                return None
            hands = list(opp)
            hands[target] = self.rules.add(hands[target], me[mine])
            return me, pair(*hands)
        if not self.rules.splits:
            return None
        high = a - 3
        low = sum(me) - high
        if not 0 <= low <= high or (high, low) == me:
            return None
        return (high, low), opp

    def actions(self, s: int) -> np.ndarray:
        return np.flatnonzero(self.legal[s])


# --------------------------------------------------------------------------
# Exact solver: the answer key
# --------------------------------------------------------------------------
class Solution:
    """Retrograde analysis.

    value[s]: +1 the mover can force a win, -1 the mover loses, 0 a draw
    (neither side can force a win, so perfect play goes round in circles).
    depth[s]: plies to the end under best play, for decided positions.
    """

    def __init__(self, game: Sticks):
        self.game = game
        n = game.n_states
        self.value = np.zeros(n, dtype=int)
        self.depth = np.zeros(n, dtype=int)
        decided = np.zeros(n, dtype=bool)
        ply = 0
        while True:
            ply += 1
            newly = []
            for s in game.live_states:
                if decided[s]:
                    continue
                acts = game.actions(s)
                nxt = game.next_state[s, acts]
                if any(game.wins[s, a] or (decided[t] and self.value[t] == -1)
                       for a, t in zip(acts, nxt)):
                    newly.append((s, 1))
                elif all(decided[t] and self.value[t] == 1 for t in nxt):
                    newly.append((s, -1))
            if not newly:
                break
            for s, v in newly:
                decided[s], self.value[s], self.depth[s] = True, v, ply

        # Value of each move, from the mover's side.
        self.move_value = np.full((n, game.n_actions), -9)
        for s in game.live_states:
            for a in game.actions(s):
                self.move_value[s, a] = (
                    1 if game.wins[s, a] else -self.value[game.next_state[s, a]])
        self.good = game.legal & (self.move_value == self.value[:, None])
        # Positions where at least one legal move throws away value.
        self.test_states = np.array(
            [s for s in game.live_states if (game.legal[s] & ~self.good[s]).any()])

    def best_actions(self, s: int) -> np.ndarray:
        """Fastest win, slowest loss, or any drawing move."""
        acts = np.flatnonzero(self.good[s])
        if self.value[s] == 0:
            return acts
        d = np.array([0 if self.game.wins[s, a]
                      else self.depth[self.game.next_state[s, a]] for a in acts])
        return acts[d == (d.min() if self.value[s] == 1 else d.max())]


def optimal_q(game: Sticks, gamma: float) -> np.ndarray:
    """The fixed point both learners are chasing, by plain value iteration."""
    q = np.where(game.legal, 0.0, -np.inf)
    while True:
        v = np.where(game.legal.any(1), q.max(1), 0.0)
        new = np.where(game.wins, 1.0, -gamma * v[game.next_state])
        new = np.where(game.legal, new, -np.inf)
        if np.abs(new[game.legal] - q[game.legal]).max() < 1e-10:
            return new
        q = new


# --------------------------------------------------------------------------
# Self-play data
# --------------------------------------------------------------------------
class SelfPlay:
    """One agent plays both sides. Half the games begin from a random position
    ("exploring starts") so rare positions are visited too."""

    def __init__(self, game: Sticks, rng: random.Random, random_start=0.5, max_plies=60):
        self.game, self.rng = game, rng
        self.random_start, self.max_plies = random_start, max_plies
        self.legal_actions = [game.actions(s).tolist() for s in range(game.n_states)]
        self.live = game.live_states.tolist()
        self.reset()

    def reset(self):
        self.s = (self.rng.choice(self.live)
                  if self.rng.random() < self.random_start else self.game.start)
        self.plies = 0

    def step(self, q_row, epsilon: float):
        s, acts = self.s, self.legal_actions[self.s]
        if self.rng.random() < epsilon:
            a = self.rng.choice(acts)
        else:
            row = q_row(s)
            best = max(row[a] for a in acts)
            a = self.rng.choice([a for a in acts if row[a] == best])
        won, nxt = bool(self.game.wins[s, a]), int(self.game.next_state[s, a])
        self.s, self.plies = nxt, self.plies + 1
        if won or self.plies >= self.max_plies:
            self.reset()
        return s, a, nxt, won


def linear(step, total, start=1.0, end=0.1, fraction=0.6):
    return start + (end - start) * min(1.0, step / (total * fraction))


# --------------------------------------------------------------------------
# Agent 1: tabular Q-learning
# --------------------------------------------------------------------------
def train_tabular(game, steps=60_000, alpha=0.5, gamma=0.95, seed=0,
                  checkpoints=(), on_checkpoint=None):
    env = SelfPlay(game, random.Random(seed))
    legal = env.legal_actions
    q = [[0.0] * game.n_actions for _ in range(game.n_states)]
    marks = set(checkpoints)
    for t in range(1, steps + 1):
        s, a, nxt, won = env.step(q.__getitem__, linear(t, steps))
        # After my move it is the opponent's turn, so their best is my worst.
        target = 1.0 if won else -gamma * max(q[nxt][b] for b in legal[nxt])
        q[s][a] += alpha * (target - q[s][a])
        if t in marks:
            on_checkpoint(t, masked(game, np.array(q)))
    return masked(game, np.array(q))


def masked(game, q):
    return np.where(game.legal, q, -np.inf)


# --------------------------------------------------------------------------
# Agent 2: DQN
# --------------------------------------------------------------------------
def features(game) -> np.ndarray:
    """Each of the four hands as a one-hot over its finger count: 20 inputs
    in the standard game."""
    n = game.rules.fingers
    x = np.zeros((game.n_states, 4 * n), dtype=np.float32)
    for s in range(game.n_states):
        me, opp = game.decode(s)
        for i, count in enumerate(me + opp):
            x[s, i * n + count] = 1
    return x


def train_dqn(game, steps=60_000, gamma=0.95, seed=0, hidden=128, lr=1e-3,
              batch=128, buffer_size=20_000, warmup=500, update_every=4,
              target_every=250, double=True, make_net=None,
              checkpoints=(), on_checkpoint=None):
    """make_net(game) returns a torch module that maps the one-hot features to
    one value per action. The default is an MLP with two hidden layers.
    target_every=1 removes the target network, double=False gives plain DQN."""
    import torch
    from torch import nn
    torch.manual_seed(seed)
    torch.set_num_threads(1)  # the network is tiny; more threads only add overhead

    x = torch.from_numpy(features(game))
    legal = torch.from_numpy(game.legal)

    def default_net(game):
        return nn.Sequential(nn.Linear(x.shape[1], hidden), nn.ReLU(),
                             nn.Linear(hidden, hidden), nn.ReLU(),
                             nn.Linear(hidden, game.n_actions))

    make_net = make_net or default_net
    net, target_net = make_net(game), make_net(game)
    target_net.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    rng = random.Random(seed)
    env = SelfPlay(game, rng)
    # Replay buffer: a ring of (state, action, next state, won) rows.
    ring = torch.zeros((buffer_size, 4), dtype=torch.int64)
    updates = 0

    def q_row(s):
        with torch.no_grad():
            return net(x[s]).tolist()

    def full_table():
        with torch.no_grad():
            return masked(game, net(x).double().numpy())

    marks = set(checkpoints)
    for t in range(1, steps + 1):
        ring[(t - 1) % buffer_size] = torch.tensor(env.step(q_row, linear(t, steps)))
        if t >= warmup and t % update_every == 0:
            filled = min(t, buffer_size)
            rows = [(t - filled + rng.randrange(filled)) % buffer_size for _ in range(batch)]
            s, a, nxt, won = ring[rows].unbind(1)
            with torch.no_grad():
                # Double DQN: the live net picks the reply, the frozen net scores it.
                frozen = target_net(x[nxt])
                chooser = net(x[nxt]) if double else frozen
                pick = chooser.masked_fill(~legal[nxt], -1e9).argmax(1, keepdim=True)
                reply = frozen.gather(1, pick).squeeze(1)
                y = torch.where(won.bool(), 1.0, -gamma * reply)
            pred = net(x[s]).gather(1, a[:, None]).squeeze(1)
            loss = nn.functional.smooth_l1_loss(pred, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            updates += 1
            if updates % target_every == 0:
                target_net.load_state_dict(net.state_dict())
        if t in marks:
            on_checkpoint(t, full_table())
    return full_table()


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------
def greedy(q):
    choice = q.argmax(1)
    return lambda s, rng: int(choice[s])


def random_player(game):
    acts = [game.actions(s) for s in range(game.n_states)]
    return lambda s, rng: int(rng.choice(acts[s]))


def perfect_player(sol):
    acts = [sol.best_actions(s) if sol.game.legal[s].any() else [] for s in range(sol.game.n_states)]
    return lambda s, rng: int(rng.choice(acts[s]))


def play(game, first, second, rng, start=None, max_plies=200) -> int:
    """+1 first player wins, -1 second player wins, 0 draw by move limit."""
    s = game.start if start is None else start
    for ply in range(max_plies):
        a = (first, second)[ply % 2](s, rng)
        if game.wins[s, a]:
            return 1 if ply % 2 == 0 else -1
        s = int(game.next_state[s, a])
    return 0


def match(game, agent, rival, games=1000, seed=0):
    """Agent alternates who starts. Returns (win, draw, loss) rates."""
    rng = np.random.default_rng(seed)
    r = np.array([play(game, agent, rival, rng) if i % 2 == 0
                  else -play(game, rival, agent, rng) for i in range(games)])
    return tuple(float((r == v).mean()) for v in (1, 0, -1))


def accuracy(sol, q) -> float:
    """Share of positions *with a wrong move available* where the agent's
    choice keeps the true value (a win stays a win, a draw stays a draw)."""
    s = sol.test_states
    return float(sol.good[s, q[s].argmax(1)].mean())


def conversion(sol, q) -> float:
    """From every won position, does the agent actually finish the job against
    a perfect defender? Catches agents that circle instead of winning."""
    rng = np.random.default_rng(0)
    won = [s for s in sol.game.live_states if sol.value[s] == 1]
    agent, rival = greedy(q), perfect_player(sol)
    return float(np.mean([play(sol.game, agent, rival, rng, start=s) == 1 for s in won]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=60_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-overflow", action="store_true", help="five or more is out")
    ap.add_argument("--no-splits", action="store_true")
    ap.add_argument("--fingers", type=int, default=5, help="the count that puts a hand out")
    args = ap.parse_args()

    game = Sticks(Rules(overflow=not args.no_overflow, splits=not args.no_splits,
                        fingers=args.fingers))
    sol = Solution(game)
    v = sol.value[game.live_states]
    print(f"{len(v)} positions: {(v == 1).sum()} won, {(v == 0).sum()} drawn, "
          f"{(v == -1).sum()} lost for the player to move")
    print("start position:", {1: "first player wins", 0: "draw", -1: "second player wins"}[
        int(sol.value[game.start])])
    for name, train in (("tabular", train_tabular), ("dqn", train_dqn)):
        q = train(game, steps=args.steps, seed=args.seed)
        w = match(game, greedy(q), random_player(game))
        p = match(game, greedy(q), perfect_player(sol))
        print(f"{name:8s} accuracy {accuracy(sol, q):.1%}  wins converted {conversion(sol, q):.1%}"
              f"  vs random W/D/L {w}  vs perfect W/D/L {p}")
