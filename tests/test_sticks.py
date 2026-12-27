import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from sticks import (Rules, Solution, Sticks, accuracy, conversion, greedy, match,
                    optimal_q, perfect_player, train_tabular)


@pytest.fixture(scope="module")
def game():
    return Sticks()


@pytest.fixture(scope="module")
def sol(game):
    return Solution(game)


def result(game, me, opp, action):
    """Hands after a move, as (mover, opponent)."""
    nxt = game.next_state[game.encode(me, opp), action]
    if nxt < 0:
        return None
    opp2, me2 = game.decode(nxt)
    return me2, opp2


def test_overflow_wraps_and_exactly_five_is_out(game):
    assert result(game, (4, 0), (3, 0), 0) == ((4, 0), (2, 0))
    assert result(game, (4, 1), (1, 0), 0) == ((4, 1), (0, 0))
    assert game.wins[game.encode((4, 1), (1, 0)), 0]


def test_five_or_more_is_out_without_overflow():
    strict = Sticks(Rules(overflow=False))
    assert result(strict, (4, 0), (3, 0), 0) == ((4, 0), (0, 0))


def test_split_can_revive_or_empty_a_hand_but_not_swap(game):
    assert result(game, (2, 0), (1, 1), 4) == ((1, 1), (1, 1))
    assert result(game, (1, 1), (1, 1), 5) == ((2, 0), (1, 1))
    assert result(game, (3, 1), (1, 1), 6) is None


def test_position_counts(game, sol):
    v = sol.value[game.live_states]
    assert len(v) == 196
    assert [(v == k).sum() for k in (1, 0, -1)] == [73, 102, 21]
    assert game.legal.sum() == 596
    assert len(sol.test_states) == 132


def test_start_is_a_draw_with_overflow_and_a_loss_without(game, sol):
    assert sol.value[game.start] == 0
    strict = Sticks(Rules(overflow=False))
    assert Solution(strict).value[strict.start] == -1


@pytest.mark.parametrize("fingers", [5, 7])
def test_two_solvers_agree(fingers):
    """Backward search and value iteration are separate methods."""
    g = Sticks(Rules(fingers=fingers))
    s = Solution(g)
    v = optimal_q(g, 0.95)[g.live_states].max(1)
    assert (np.sign(np.round(v, 6)) == s.value[g.live_states]).all()


def test_q_table_learns_perfect_play(game, sol):
    q = train_tabular(game, seed=0)
    assert accuracy(sol, q) == 1
    assert conversion(sol, q) == 1
    assert match(game, greedy(q), perfect_player(sol), games=50) == (0, 1, 0)


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_website_uses_the_same_rules(game):
    """Runs the rules code from docs/index.html and compares every move."""
    js = (ROOT / "docs" / "index.html").read_text()
    code = "const " + js[js.index("P=[];for"):js.index("const acts=")]
    out = subprocess.run(
        ["node", "-e", code + "console.log(JSON.stringify(NEXT.map(r=>Array.from({length:8},(_,a)=>r[a]??-1))))"],
        capture_output=True, text=True, check=True).stdout
    assert (np.array(json.loads(out)) == game.next_state).all()
