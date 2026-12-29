# How size, architecture, and training change the result

A network can learn Sticks with almost any reasonable shape. The schedule of the target network matters much more than the number of layers or the type of layer.

We trained 43 configurations with five random seeds each, for 215 runs. **Accuracy** is the share of tricky positions where the agent keeps the best available result. A tricky position is one where at least one legal move gives away a win or a draw. "Moves to 95%" is the first checkpoint after which accuracy stays at 95% or above, as the median of five runs.

The baseline DQN has two hidden layers of 128 units, trains for 60,000 self-play moves, and learns once every four moves.

## The target network held the DQN back

A DQN learns from target values that a second, older network supplies. The baseline refreshes that target network every 250 updates, which is every 1,000 moves.

| Refresh | Moves to 95% | Perfect runs |
| --- | ---: | ---: |
| Every 1,000 updates | Not reached | 0 of 5 |
| Every 250 updates (baseline) | 20,000 | 4 of 5 |
| Every 50 updates | 4,000 | 5 of 5 |
| Every 10 updates | 4,000 | 5 of 5 |
| No target network | 3,000 | 4 of 5 |
| Q-table, for comparison | 10,000 | 5 of 5 |

![Accuracy during training for five refresh settings. No target network, 10 updates, and 50 updates learn fastest. A refresh every 1,000 updates stays below 82%](../figures/target_refresh.png)

The likely cause is how a win spreads through the game. Only a move that ends the game gives a reward. Each refresh passes that reward back by about one move, and the longest forced win takes 25 moves. A run with 1,000 updates between refreshes gets only about 15 refreshes.

Our first comparison had concluded that the Q-table needs fewer moves than the DQN. That conclusion was wrong for a tuned DQN.

We also tried to tune the Q-table. A full-size step (`alpha=1.0`) did not reach 95% sooner.

## Width matters up to 32 units

![Final accuracy by width and by depth. Accuracy reaches 100% at 32 units and at one hidden layer](../figures/sizes.png)

Networks with 4, 8, or 16 units in each layer did not play perfectly in any run. With 32 units, all five runs did. The 512-unit network has 139 times as many weights as the 32-unit network and gains nothing.

## One hidden layer is enough

A linear model stays at 65.8%, because the value of your hand depends on the hands of your opponent. One hidden layer reaches perfect play in all five runs, and so do three and four layers. The single layer also reaches 95% in about half as many moves as the deeper networks.

## Architecture changes little

![Moves to 95%, perfect runs, and seconds for one run, by architecture. The DQN architectures all need 20,000 to 22,500 moves, and attention takes 126 seconds](../figures/architectures.png)

- **Dueling and residual networks** match the baseline within one or two positions.
- **The attention network** treats each hand as a token. It takes about 126 seconds for each run, and two of five runs are perfect.
- **Raw counts** replace the one-hot input with four plain numbers. Two of five runs are perfect. Finger counts wrap around, so a count of 4 is not always stronger than a count of 1.
- **Lookup** stores one free weight for each pair of position and move, but trains like a DQN. It needs 22,500 moves, so the slow start of the baseline does not come from the network. Without a target network, it needs 6,000.

## The DQN pulls ahead as the game grows

![Moves to 95% accuracy by game size. The Q-table rises from 20,000 to 130,000 moves, and the DQN rises from 4,000 to 10,000](../figures/game_size.png)

These runs last 200,000 moves. The Q-table must visit each position itself. The DQN shares what it learns between similar positions, so it needs far fewer moves on the larger games.

Neither agent plays the 11-finger game perfectly after 200,000 moves. The Q-table ends at 99.1% and the DQN at 98.8%. With 600,000 moves, two of five Q-tables are perfect and the other three make one mistake each. With 2 million moves, all five Q-tables are perfect. The DQN does not improve: four runs of 600,000 moves average 98.1%. The DQN is faster to a good level, but the Q-table is better at the end.

## Self-play teaches more than a random opponent

We trained a second Q-table that only played against random moves. Both tables made 60,000 moves of their own.

| Trained against | Accuracy | Wins against random play | Losses against perfect play |
| --- | ---: | ---: | ---: |
| Itself | 100% | 100% | 0% |
| A random player | 76.4% | 99.7% to 100% | 83% to 100% |

The second Q-table learned to beat a player that does not punish mistakes.

## Agents do not transfer between house rules

We trained agents under one overflow rule and graded the same moves under the other. Each number is the mean accuracy of five runs.

| Agent | Trained with wrap-around | Graded without it |
| --- | ---: | ---: |
| Q-table | 100% | 86.0% |
| Tuned DQN | 100% | 79.1% |

Neither agent can see which rule applies. The DQN loses more accuracy than the Q-table.

## Limits

- Five seeds show large differences, not small ones. Do not rank two settings that differ by one or two positions.
- Exploration falls over the first 60% of a run, so the 200,000-move runs learn on a slower schedule. Compare moves only between runs of the same length.
- Checkpoints are 2,500 moves apart after 10,000 moves, and 10,000 apart in the longer runs. "Moves to 95%" is no more exact than that.
- The DQN in the 600,000-move runs has no target network, and we did not tune it for longer runs.
- The seconds come from a two-core machine that trained two agents at once.

## All results

"Values" is the number of weights in the network, or the number of legal pairs of position and move for the Q-table.

<!-- results start -->
| Group | Setting | Values | Mean accuracy | Perfect runs | Moves to 95% | Seconds |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| baseline | Q-table | 596 | 100.0% | 5 of 5 | 10,000 | 0.1 |
| baseline | DQN | 20,232 | 99.8% | 4 of 5 | 20,000 | 19.1 |
| target refresh | 50 | 20,232 | 100.0% | 5 of 5 | 4,000 | 19.2 |
| target refresh | 10 | 20,232 | 100.0% | 5 of 5 | 4,000 | 20.0 |
| target refresh | 1000 | 20,232 | 78.8% | 0 of 5 | reached in 0 of 5 | 20.4 |
| training | No target network | 20,232 | 99.8% | 4 of 5 | 3,000 | 21.3 |
| training | No double DQN | 20,232 | 100.0% | 5 of 5 | 20,000 | 18.6 |
| training | Update every 16 moves | 20,232 | 100.0% | 5 of 5 | 12,500 | 5.8 |
| training | Update every move | 20,232 | 100.0% | 5 of 5 | 20,000 | 80.6 |
| tuned | Q-table, full step | 596 | 99.8% | 4 of 5 | 10,000 | 0.1 |
| tuned | Lookup, no target network | 5,000 | 100.0% | 5 of 5 | 6,000 | 9.6 |
| width | 4 | 144 | 66.7% | 0 of 5 | reached in 0 of 5 | 11.1 |
| width | 8 | 312 | 82.7% | 0 of 5 | reached in 0 of 5 | 11.2 |
| width | 16 | 744 | 96.8% | 0 of 5 | reached in 4 of 5 | 12.5 |
| width | 32 | 1,992 | 100.0% | 5 of 5 | 15,000 | 12.1 |
| width | 64 | 6,024 | 100.0% | 5 of 5 | 20,000 | 13.6 |
| width | 256 | 73,224 | 100.0% | 5 of 5 | 20,000 | 36.4 |
| width | 512 | 277,512 | 100.0% | 5 of 5 | 22,500 | 90.5 |
| depth | 0 | 168 | 65.8% | 0 of 5 | reached in 0 of 5 | 7.5 |
| depth | 1 | 3,720 | 100.0% | 5 of 5 | 10,000 | 12.1 |
| depth | 3 | 36,744 | 100.0% | 5 of 5 | 22,500 | 27.4 |
| depth | 4 | 53,256 | 100.0% | 5 of 5 | 22,500 | 34.1 |
| architecture | Dueling | 20,361 | 100.0% | 5 of 5 | 22,500 | 23.4 |
| architecture | Residual | 36,744 | 99.7% | 3 of 5 | 20,000 | 24.5 |
| architecture | Raw counts | 18,184 | 99.4% | 2 of 5 | 20,000 | 21.8 |
| architecture | Lookup | 5,000 | 100.0% | 5 of 5 | 22,500 | 8.9 |
| architecture | Attention | 18,408 | 99.5% | 2 of 5 | 22,500 | 125.9 |
| game size | Q-table, 5 fingers | 596 | 100.0% | 5 of 5 | 20,000 | 0.2 |
| game size | Q-table, 7 fingers | 2,952 | 99.9% | 4 of 5 | 30,000 | 0.3 |
| game size | DQN, 5 fingers | 20,232 | 100.0% | 5 of 5 | 30,000 | 67.9 |
| game size | Q-table, 9 fingers | 9,584 | 99.9% | 0 of 5 | 60,000 | 0.3 |
| game size | DQN, 7 fingers | 21,514 | 100.0% | 5 of 5 | 20,000 | 67.3 |
| game size | Q-table, 11 fingers | 24,450 | 99.1% | 0 of 5 | 130,000 | 0.3 |
| game size | DQN, 9 fingers | 22,796 | 99.7% | 1 of 5 | 20,000 | 67.9 |
| game size | DQN, 11 fingers | 24,078 | 98.4% | 0 of 5 | 20,000 | 67.2 |
| tuned game size | Q-table, 5 fingers | 596 | 100.0% | 5 of 5 | 20,000 | 0.2 |
| tuned game size | Q-table, 7 fingers | 2,952 | 99.9% | 4 of 5 | 30,000 | 0.3 |
| tuned game size | DQN, 5 fingers | 20,232 | 100.0% | 5 of 5 | 4,000 | 72.7 |
| tuned game size | Q-table, 9 fingers | 9,584 | 99.9% | 1 of 5 | 70,000 | 0.3 |
| tuned game size | DQN, 7 fingers | 21,514 | 99.9% | 4 of 5 | 4,000 | 76.2 |
| tuned game size | Q-table, 11 fingers | 24,450 | 99.1% | 0 of 5 | 130,000 | 0.3 |
| tuned game size | DQN, 9 fingers | 22,796 | 99.9% | 3 of 5 | 8,000 | 71.4 |
| tuned game size | DQN, 11 fingers | 24,078 | 98.8% | 0 of 5 | 10,000 | 77.4 |
<!-- results end -->

## Run the experiments

Run these commands from the root of the repository:

```bash
python experiments/run.py
python experiments/table.py
python experiments/extras.py
python experiments/maps.py
python experiments/plots.py
```

The first command skips every run that `results.jsonl` already holds. To repeat a run, delete its line from that file. All 215 runs take about an hour on two CPU cores.
