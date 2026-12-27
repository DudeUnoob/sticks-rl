"""Draw the README charts from results.jsonl into figures/.

	python experiments/plots.py
"""
from pathlib import Path
from statistics import mean, median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from summary import load, moves_to_goal

FIGS = Path(__file__).resolve().parent.parent / "figures"
BLUE, ORANGE, GREY, INK, MUTED = "#257de0", "#f47230", "#a3a3a3", "#191919", "#666666"
plt.rcParams.update({"font.size": 12, "axes.edgecolor": "#cccccc", "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "figure.facecolor": "white"})
R = load()


def frame(title, xlabel, ylabel=None, size=(9, 4.6)):
    fig, ax = plt.subplots(figsize=size)
    ax.set_title(title, loc="left", color=INK, fontsize=14, pad=14)
    ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)
    return fig, ax


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGS / name, dpi=160)
    plt.close(fig)


def learning_curves():
    fig, ax = frame("The target network refresh sets the pace of the DQN",
                    "Self-play moves (thousands)", "Accuracy on tricky positions")
    for key, color, label in (
            (("baseline", "DQN"), GREY, "DQN, refresh every 250 updates"),
            (("baseline", "Q-table"), BLUE, "Q-table"),
            (("target refresh", "50"), ORANGE, "DQN, refresh every 50 updates")):
        curves = [r["curve"] for r in R[key]]
        x = [p[0] / 1000 for p in curves[0]]
        y = [[c[i][1] for c in curves] for i in range(len(x))]
        ax.fill_between(x, [min(v) for v in y], [max(v) for v in y], color=color, alpha=.18, lw=0)
        ax.plot(x, [mean(v) for v in y], color=color, lw=2.2, label=label)
    ax.set_xlim(0, 40)
    ax.set_ylim(.35, 1.06)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.legend(frameon=False, loc="lower right", fontsize=11,
              title="Mean of 5 runs, band = lowest to highest", alignment="left")
    save(fig, "learning_curves.png")


def width():
    fig, ax = frame("The DQN needs about 32 units in each layer",
                    "Units in each of two hidden layers (log scale)", "Final accuracy")
    runs = {int(k[1]): v for k, v in R.items() if k[0] == "width"}
    runs[128] = R["baseline", "DQN"]
    xs = sorted(runs)
    for x in xs:
        ax.plot([x] * 5, [r["final"] for r in runs[x]], "o", color=BLUE, ms=8, alpha=.35, mew=0)
    ax.plot(xs, [mean(r["final"] for r in runs[x]) for x in xs], color=BLUE, lw=2.2)
    for x in xs:
        m = mean(r["final"] for r in runs[x])
        ax.annotate(f"{m:.0%}" if m in (1,) else f"{m:.1%}", (x, m), (0, 12) if m > .95 else (12, -14),
                    textcoords="offset points", ha="center" if m > .95 else "left", color=INK, fontsize=11)
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs, [str(x) for x in xs])
    ax.minorticks_off()
    ax.set_ylim(.55, 1.06)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    save(fig, "width.png")


def game_size():
    fig, ax = frame("On larger games, the DQN needs far fewer moves",
                    "Finger count that puts a hand out", "Moves to 95% accuracy (thousands)")
    sizes = (5, 7, 9, 11)
    for group, agent, color, off in (("game size", "Q-table", BLUE, 10), ("tuned game size", "DQN", ORANGE, 10)):
        y = [median(moves_to_goal(r) for r in R[group, f"{agent}, {f} fingers"]) / 1000 for f in sizes]
        ax.plot(sizes, y, "o-", color=color, lw=2.2, ms=8, label=agent)
        for f, v in zip(sizes, y):
            ax.annotate(f"{v:g}", (f, v), (0, off), textcoords="offset points", ha="center", color=INK, fontsize=11)
    ax.set_xticks(sizes, ["5\n196 positions", "7\n729", "9\n1,936", "11\n4,225"])
    ax.set_ylim(0, 150)
    ax.legend(frameon=False, loc="upper left", title="Median of 5 runs", alignment="left",
              labels=["Q-table", "DQN with no target network"])
    save(fig, "game_size.png")


if __name__ == "__main__":
    FIGS.mkdir(exist_ok=True)
    learning_curves()
    width()
    game_size()
