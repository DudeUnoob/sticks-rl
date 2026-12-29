# Sticks: Q-learning and a DQN, graded against perfect play

Two reinforcement learning agents teach themselves the finger game Sticks, also called Chopsticks. An exact solver knows the right move in every position, so you can count each agent's mistakes.

**[Play against the agents in your browser](https://dudeunoob.github.io/sticks-rl/)**

[![A game in progress on the website, with the agent's hands at the top and yours at the bottom](figures/screenshot.png)](https://dudeunoob.github.io/sticks-rl/)

## Play the game

Open the link above. You can also clone the repository and open `docs/index.html`. The page is one file, so it needs no server and no installation.

Start against an agent with 1,000 or 5,000 moves of training. Perfect play ends in a draw, so you cannot beat an agent that plays perfectly.

## Watch the agents learn

Each square is one position in the game. An orange square is a position where the agent picks a wrong move.

![Animated map of mistakes for three agents during training. The tuned DQN clears its mistakes first, then the Q-table, then the first DQN](figures/learning_map.gif)

The two DQNs differ in one setting. The tuned DQN refreshes its target network every 50 updates, and the first DQN refreshes it every 250. The website has an interactive version of the map.

## What we found

- **Perfect play is a draw.** The second player can force a win if five or more puts a hand out and totals do not wrap around.
- **One setting decided the first comparison.** Our first DQN needed about twice as many moves as the Q-table. The tuned DQN needed fewer than half as many.
- **A small network is enough.** Two layers of 32 units reach perfect play. Two layers of 16 units do not.
- **The DQN gains more on larger games.** When a hand is out at 11, the Q-table needs about 130,000 moves to reach 95% accuracy. A DQN needs about 10,000. With 2 million moves, the Q-table plays that game perfectly.
- **The Q-table is much faster on the clock.** It trains in about 0.1 seconds. The DQN takes about 19 seconds on one CPU core.

![Accuracy by number of self-play moves. The tuned DQN learns first, then the Q-table, then the first DQN](figures/learning_curves.png)

![Moves to 95% accuracy by game size. The Q-table rises from 20,000 to 130,000 moves, and the DQN rises from 4,000 to 10,000](figures/game_size.png)

The runs in the second chart are longer and explore for longer. Their counts for the five-finger game are higher than in the first chart.

[Read about every experiment](experiments/README.md), with the results for width, depth, architecture, and game size.

## The answer key

The solver finds the result of every position under perfect play. Find your hands on the left and your opponent's hands along the bottom.

<img src="figures/solution_map.png" width="560" alt="Map of all 196 positions with the result for the player to move: 73 wins, 102 draws, and 21 losses">

## Train the agents

You need Python 3.10 or later. A GPU is not necessary.

```bash
git clone https://github.com/DudeUnoob/sticks-rl
cd sticks-rl
pip install -r requirements.txt
python sticks.py
```

The last command solves the game, trains both agents, and prints their scores. These options change the game:

| Option | Effect |
| --- | --- |
| `--fingers 7` | A hand is out at 7 instead of 5 |
| `--no-overflow` | A hand is out at 5 or more, and totals do not wrap around |
| `--no-splits` | Players cannot move fingers between their own hands |
| `--steps 20000` | Train for 20,000 moves instead of 60,000 |

To train your own network, pass `make_net` to `train_dqn`:

```python
from networks import build
from sticks import Solution, Sticks, accuracy, train_dqn

game = Sticks()
q = train_dqn(game, make_net=build("mlp", width=32, depth=2), target_every=50)
print(accuracy(Solution(game), q))
```

To learn how the code works step by step, open the notebook `sticks_rl.ipynb`. The notebook holds its own copy of the code for the five-finger game.

## The rules

Each player starts with one finger up on each hand. You win when both of your opponent's hands are out.

- **Attack:** Tap one of your opponent's live hands with one of your live hands. The tapped hand gains your finger count.
- **Overflow:** A total above five wraps around, so 4 + 3 becomes 2. A total of exactly five puts the hand out.
- **Split:** Move fingers between your own hands instead of an attack. A split can revive a hand that is out, or empty a live hand. A swap of your two hands is not a legal move.

The website adds one rule. The game is a draw when the same position occurs three times.

## Files

| Path | Contents |
| --- | --- |
| `sticks.py` | The rules, the solver, both agents, and the tests of skill |
| `networks.py` | The network architectures |
| `sticks_rl.ipynb` | A guided lesson that builds both agents |
| `experiments/` | The experiment runner, the raw results, and the charts |
| `docs/` | The website and the script that builds it |
| `tests/` | Tests for the rules, the solver, the Q-table, and the website |

Run the tests with this command. The website test needs Node.js, and pytest skips the test if Node.js is missing.

```bash
python -m pytest
```
