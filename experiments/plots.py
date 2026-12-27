"""Draw the README charts from results.jsonl into figures/.

	python experiments/plots.py
"""
import json
from pathlib import Path
from statistics import mean, median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from summary import load, moves_to_goal

FIGS = Path(__file__).resolve().parent.parent / "figures"
BLUE, ORANGE, GREY, INK, MUTED = "#257de0", "#f47230", "#a3a3a3", "#191919", "#666666"
plt.rcParams.update({"font.size": 12, "axes.edgecolor": "#cccccc", "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "figure.facecolor": "white"})
R = load()
MAPS = json.loads(Path(__file__).with_name("maps.json").read_text())
RAMP = ["#84b9f3", "#519ced", "#257de0", "#1757ac", "#0e2f63"]  # one hue, light to dark


def style(ax, title, xlabel, grid="y"):
    ax.set_title(title, loc="left", color=INK, fontsize=14, pad=14)
    ax.set_xlabel(xlabel)
    ax.grid(axis=grid, color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)


def frame(title, xlabel, ylabel=None, size=(9, 4.6)):
    fig, ax = plt.subplots(figsize=size)
    style(ax, title, xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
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


def sizes():
    """Final accuracy by width and by depth, side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True, width_ratios=[8, 5])
    base = R["baseline", "DQN"]
    panels = (("width", {128: base}, "Width: 32 units are enough", "Units in each of two hidden layers"),
              ("depth", {2: base}, "Depth: one hidden layer is enough", "Hidden layers of 128 units"))
    for ax, (group, extra, title, xlabel) in zip(axes, panels):
        runs = {int(k[1]): v for k, v in R.items() if k[0] == group} | extra
        xs = sorted(runs)
        style(ax, title, xlabel)
        ax.plot(range(len(xs)), [mean(r["final"] for r in runs[x]) for x in xs], color=BLUE, lw=2)
        for i, x in enumerate(xs):
            f = [r["final"] for r in runs[x]]
            ax.plot([i] * 5, f, "o", color=BLUE, ms=9, alpha=.45, mec="white", mew=1.5)
            if mean(f) < .95:
                ax.annotate(f"{mean(f):.0%}", (i, mean(f)), (13, -12), textcoords="offset points", color=INK)
        ax.set_xticks(range(len(xs)), [str(x) for x in xs])
        ax.set_xlim(-.5, len(xs) - .5)
    axes[0].set_ylim(.55, 1.03)
    axes[0].set_ylabel("Final accuracy (dots = runs, line = mean)")
    axes[0].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    save(fig, "sizes.png")


def target_refresh():
    fig, ax = frame("A slow target network holds the DQN back",
                    "Self-play moves (thousands)", "Accuracy on tricky positions, mean of 5 runs")
    lines = ((("training", "No target network"), "No target network", RAMP[4]),
             (("target refresh", "10"), "Every 10 updates", RAMP[3]),
             (("target refresh", "50"), "Every 50 updates", RAMP[2]),
             (("baseline", "DQN"), "Every 250 updates", RAMP[1]),
             (("target refresh", "1000"), "Every 1,000 updates", RAMP[0]))
    for key, label, color in lines:
        curves = [r["curve"] for r in R[key]]
        ax.plot([p[0] / 1000 for p in curves[0]], [mean(c[i][1] for c in curves) for i in range(len(curves[0]))],
                color=color, lw=2.4, label=label)
    ax.set_xlim(0, 60)
    ax.set_ylim(.35, 1.03)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.legend(frameon=False, loc="lower right", fontsize=11, title="Target network refresh", alignment="left")
    save(fig, "target_refresh.png")


def architectures():
    rows = [("Q-table", ("baseline", "Q-table")), ("Lookup", ("architecture", "Lookup")),
            ("Plain network", ("baseline", "DQN")), ("Raw counts", ("architecture", "Raw counts")),
            ("Residual", ("architecture", "Residual")), ("Dueling", ("architecture", "Dueling")),
            ("Attention", ("architecture", "Attention"))][::-1]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.4), sharey=True)
    fig.suptitle("Every DQN architecture learns at a similar pace, but attention costs the most time",
                 x=.012, ha="left", color=INK, fontsize=14)
    titles = ("Moves to 95% (thousands)", "Perfect runs, out of 5", "Seconds for one run")
    for ax, title in zip(axes, titles):
        style(ax, "", "", grid="x")
        ax.set_title(title, loc="left", color=MUTED, fontsize=12)
        ax.spines["bottom"].set_visible(False)
    for i, (label, key) in enumerate(rows):
        runs, color = R[key], GREY if label == "Q-table" else BLUE
        moves = [moves_to_goal(r) / 1000 for r in runs]
        axes[0].plot(moves, [i] * 5, "o", color=color, ms=10, alpha=.5, mec="white", mew=1.5)
        axes[0].plot([median(moves)] * 2, [i - .27, i + .27], color=INK, lw=2)
        perfect = sum(r["final"] == 1 for r in runs)
        for j in range(5):
            axes[1].plot(j + 1, i, "o", ms=13, color=color if j < perfect else "#ececec")
        t = mean(r["seconds"] for r in runs)
        axes[2].barh(i, t, height=.5, color=color)
        axes[2].text(t + 2, i, f"{t:.1f}" if t < 1 else f"{t:.0f}", va="center", color=INK)
    axes[0].set_yticks(range(len(rows)), [r[0] for r in rows], color=INK)
    axes[0].set_xlim(0, 30)
    axes[0].text(0, -.17, "Dot = one run, bar = median", transform=axes[0].transAxes, color=MUTED, fontsize=11)
    axes[1].set_xlim(.3, 5.7)
    axes[1].set_xticks([])
    axes[1].grid(False)
    axes[2].set_xlim(0, 145)
    axes[2].set_xticks([])
    axes[2].grid(False)
    save(fig, "architectures.png")


def grid_axes(ax, title):
    """An empty 14 by 14 map: your hands down the side, the opponent's along the top."""
    names = [f"{h}·{l}" for h in range(5) for l in range(h + 1)][1:]
    ax.set_xlim(0, 14)
    ax.set_ylim(14, 0)
    ax.set_aspect("equal")
    ax.set_xticks([i + .5 for i in range(14)], names, fontsize=7.5)
    ax.set_yticks([i + .5 for i in range(14)], names, fontsize=7.5)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_title(title, loc="left", color=INK, fontsize=13)


def cells(ax, text, colors):
    for i, c in enumerate(text):
        ax.add_patch(plt.Rectangle((i % 14 + .05, i // 14 + .05), .9, .9, color=colors[c], lw=0))


def solution_map():
    fig, ax = plt.subplots(figsize=(7.2, 7.6))
    grid_axes(ax, "")
    ax.set_title("Your move: can you force a win?", loc="left", color=INK, fontsize=15, pad=46)
    cells(ax, MAPS["value"], {"W": BLUE, "D": "#ececec", "L": ORANGE})
    for i, c in enumerate(MAPS["value"]):
        ax.text(i % 14 + .5, i // 14 + .53, {"W": "W", "D": "", "L": "L"}[c], ha="center", va="center",
                fontsize=10, color="white" if c == "W" else INK)
    v = MAPS["value"]
    key(ax, ((BLUE, f"Win ({v.count('W')})"), ("#ececec", f"Draw ({v.count('D')})"), (ORANGE, f"Loss ({v.count('L')})")))
    ax.set_xlabel("Opponent's hands")
    ax.set_ylabel("Your hands")
    save(fig, "solution_map.png")


def key(ax, items):
    for j, (color, label) in enumerate(items):
        ax.add_patch(plt.Rectangle((j * 3.6, -.95), .55, .55, color=color, lw=0, clip_on=False))
        ax.text(j * 3.6 + .75, -.65, label, va="center", color=INK, fontsize=11)


def learning_map():
    """An animated map of mistakes, and a still version of its key moments."""
    colors = {"x": ORANGE, "o": "#9dc8f7", ".": "#f1f1f1"}
    frames = []
    for i, step in enumerate(MAPS["steps"]):
        fig, axes = plt.subplots(1, 3, figsize=(12, 5), dpi=90)
        fig.subplots_adjust(left=.035, right=.99, top=.76, bottom=.06, wspace=.13)
        fig.text(.035, .93, f"After {step:,} moves of self-play", fontsize=18, color=INK, weight="bold")
        for x, color, label in ((.60, ORANGE, "Mistake"), (.70, colors["o"], "Right move"), (.815, colors["."], "No wrong move exists")):
            fig.patches.append(plt.Rectangle((x, .932), .012, .03, transform=fig.transFigure, color=color))
            fig.text(x + .017, .934, label, fontsize=11, color=INK)
        for ax, (name, rows) in zip(axes, MAPS["agents"].items()):
            n = rows[i].count("x")
            grid_axes(ax, f"{name}: {n} mistake{'' if n == 1 else 's'}")
            cells(ax, rows[i], colors)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
        plt.close(fig)
    palette = frames[0].quantize(64)
    small = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    small[0].save(FIGS / "learning_map.gif", save_all=True, append_images=small[1:], loop=0,
                  duration=[450] * (len(small) - 1) + [3500], optimize=False)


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
    for draw in (learning_curves, target_refresh, sizes, architectures, game_size, solution_map, learning_map):
        draw()
