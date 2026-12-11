"""Draw the README figures from the audited benchmark summary."""

import argparse
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
from bench.report import TASKS, NAMES, LENGTHS

COL = {"source": "#936116", "transfer": "#00766F", "target": "#2B405D", "empty": "#737880"}
MARK = {"source": "^", "transfer": "o", "target": "s", "empty": "x"}
LAB = {
    "source": "Native Ministral 8B",
    "transfer": "Mapped Qwen 14B",
    "target": "Native Qwen 14B",
    "empty": "Qwen, question only",
}
ARM = ("source", "transfer", "target", "empty")
GRID = "#DBDFDF"
INK = "#192D35"


def style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK,
            "xtick.color": "#475A62",
            "ytick.color": INK,
            "text.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelsize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "savefig.facecolor": "white",
        }
    )


def legend(fig, arms=ARM):
    handles = [
        Line2D([], [], linestyle="none", marker=MARK[a], markersize=7, color=COL[a], label=LAB[a])
        for a in arms
    ]
    fig.legend(
        handles=handles,
        ncol=len(handles),
        bbox_to_anchor=(0.07, 0.815),
        loc="center left",
        frameon=False,
        handlelength=1,
        handletextpad=0.45,
        columnspacing=1.7,
        borderaxespad=0,
        fontsize=10,
    )


def title(fig, headline, sub):
    fig.text(0.07, 0.947, headline, ha="left", va="top", size=20, weight="bold")
    fig.text(0.07, 0.875, sub, ha="left", va="top", size=11, color="#52656B")


def save(fig, path):
    fig.savefig(path, dpi=165, metadata={"Software": "KV Crosswalk / Matplotlib"})
    plt.close(fig)


def panel(ax):
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, pad=7)
    ax.spines["left"].set_visible(False)


def benchmark(s, dest):
    f = plt.figure(figsize=(11.4, 5.9))
    title(
        f,
        "Answer quality on four public datasets",
        "Same documents and questions for all four paths. Scores range from 0 to 100.",
    )
    legend(f)
    ax = f.add_axes([0.235, 0.19, 0.39, 0.51])
    d = f.add_axes([0.70, 0.19, 0.255, 0.51], sharey=ax)
    y = np.array([3, 2, 1, 0])
    for k in (0, 1, 2):
        for a in (ax, d):
            a.axhline(k + 0.5, color=GRID, linewidth=0.65)
    offsets = {"source": 0.13, "transfer": 0.0, "target": -0.13, "empty": -0.24}
    for a in ARM:
        ax.scatter(
            [s["tasks"][t][a]["score"] for t in TASKS],
            y + offsets[a],
            s=47 if a == "transfer" else 32,
            marker=MARK[a],
            color=COL[a],
            zorder=3,
        )
    ax.set_yticks(
        y,
        labels=[
            f"{NAMES[t]}\n{'Accuracy' if t in ('boolq', 'quality') else 'Answer F1'} · n={s['tasks'][t]['n']}"
            for t in TASKS
        ],
    )
    ax.tick_params(axis="y", labelsize=10, pad=12)
    ax.set_xlim(-2, 102)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Score")
    d.axvline(0, c="#829092", lw=1)
    delta = [s["tasks"][t]["transfer_minus_target"] for t in TASKS]
    lower = min(-10, min(v["lo"] for v in delta) - 6)
    upper = max(12, max(v["hi"] for v in delta) + 5)
    for yi, v in zip(y, delta):
        d.plot([v["lo"], v["hi"]], [yi, yi], color=COL["transfer"], lw=2)
        d.scatter([v["score"]], [yi], color=COL["transfer"], s=35, zorder=3)
        d.annotate(
            f"{v['score']:+.1f}",
            (v["score"], yi),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            size=9,
            weight="bold",
        )
    d.set_xlim(lower, upper)
    d.xaxis.set_major_locator(MaxNLocator(5))
    d.set_xlabel("Mapped minus native Qwen (points)")
    d.tick_params(axis="y", labelleft=False)
    for a in (ax, d):
        panel(a)
        a.set_ylim(-0.48, 3.48)
        a.grid(axis="x", color=GRID, lw=0.65)
    f.text(
        0.07,
        0.066,
        "Right panel: paired 95% bootstrap intervals, resampling whole documents. Each task uses its own metric.",
        fontsize=9,
        color="#52656B",
    )
    save(f, dest / "public-quality.png")


def xlength(ax):
    ax.set_xscale("log", base=2)
    ax.set_xlim(225, 4650)
    ax.set_xticks(LENGTHS, labels=["256", "512", "1,024", "2,048", "4,096"])
    ax.set_xlabel("Qwen document tokens (nominal)")
    panel(ax)
    ax.grid(axis="y", color=GRID, lw=0.7)


def lengths(s, dest):
    f = plt.figure(figsize=(10.4, 5.7))
    title(
        f,
        "Does the answer survive more surrounding text?",
        "The same 48 BoolQ questions at each length. The complete evidence passage stays in the document.",
    )
    legend(f)
    ax = f.add_axes([0.10, 0.20, 0.84, 0.50])
    for a in ("empty", "source", "target", "transfer"):
        series = [s["sweep"][str(n)][a] for n in LENGTHS]
        ys = [v["score"] for v in series]
        if a == "transfer":
            ax.fill_between(
                LENGTHS,
                [v["lo"] for v in series],
                [v["hi"] for v in series],
                color=COL[a],
                alpha=0.12,
                linewidth=0,
            )
        ax.plot(
            LENGTHS,
            ys,
            c=COL[a],
            marker=MARK[a],
            ls="--" if a == "empty" else "-",
            ms=6,
            lw=2.6 if a == "transfer" else 1.5,
        )
    ax.set_ylim(0, 103)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Answer accuracy (%)")
    xlength(ax)
    f.text(
        0.07,
        0.063,
        "Shading: 95% item-bootstrap interval for transfer. Balanced yes/no labels; 16 evidence passages per position band.",
        fontsize=9,
        color="#52656B",
    )
    save(f, dest / "context-quality.png")


def latency(s, dest):
    f = plt.figure(figsize=(10.4, 5.7))
    title(
        f,
        "Time to the first generated token",
        "One H100 80 GB, batch size one. Tokenization, sender mapping and receiver import are timed.",
    )
    legend(f, ("source", "transfer", "target"))
    ax = f.add_axes([0.10, 0.20, 0.78, 0.50])
    for a, offset in (("source", -0.027), ("target", 0), ("transfer", 0.027)):
        arr = [s["timing"][str(n)][a] for n in LENGTHS]
        xs = np.array(LENGTHS, dtype=float) * (2**offset)
        med = [v["p50"] for v in arr]
        ax.plot(
            xs,
            med,
            lw=2.6 if a == "transfer" else 1.5,
            marker=MARK[a],
            ms=6,
            color=COL[a],
            zorder=4,
        )
        for x, v in zip(xs, arr):
            ax.vlines(x, v["q1"], v["q3"], lw=3, color=COL[a], alpha=0.48)
        ax.annotate(
            f"{med[-1]:.0f} ms",
            (xs[-1], med[-1]),
            xytext=(10, 0),
            textcoords="offset points",
            va="center",
            color=COL[a],
            size=10,
            weight="bold",
        )
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Median latency (ms)")
    xlength(ax)
    f.text(
        0.07,
        0.063,
        "Whiskers: middle 50% of 16 paired requests per length. Both models and the adapter are resident on the same GPU.",
        fontsize=9,
        color="#52656B",
    )
    save(f, dest / "first-token-latency.png")


def format_check(s, dest):
    f = plt.figure(figsize=(10.4, 5.7))
    title(
        f,
        "What happens when Qwen must choose yes or no?",
        "The same mapped cache and same 48 questions; only the answer-selection rule changes.",
    )
    ax = f.add_axes([0.10, 0.20, 0.84, 0.50])
    free = [s["sweep"][str(n)]["transfer"]["score"] for n in LENGTHS]
    ranked = [s["diagnostic"][str(n)]["transfer"]["score"] for n in LENGTHS]
    valid = [100 * s["diagnostic"][str(n)]["transfer"]["valid_greedy_labels"] / 48 for n in LENGTHS]
    styles = [
        (free, COL["transfer"], "o", "-", "Free answer correct"),
        (ranked, COL["target"], "s", "-", "Restricted choice correct"),
        (valid, COL["source"], "^", "--", "Free answer starts with yes/no"),
    ]
    for values, color, mark, ls, label in styles:
        ax.plot(LENGTHS, values, marker=mark, ls=ls, color=color, lw=2, ms=6, label=label)
    handles, labels = ax.get_legend_handles_labels()
    f.legend(
        handles,
        labels,
        ncol=3,
        bbox_to_anchor=(0.07, 0.815),
        loc="center left",
        frameon=False,
        borderaxespad=0,
        fontsize=10,
    )
    ax.axhline(50, lw=1, color="#889694", ls=":", zorder=0)
    ax.set_ylim(-2, 103)
    ax.set_ylabel("Share of questions (%)")
    ax.set_yticks([0, 25, 50, 75, 100])
    xlength(ax)
    f.text(
        0.07,
        0.063,
        "Dotted reference: 50% chance on this balanced set. The restricted decoder picks the more probable legal label.",
        fontsize=9,
        color="#52656B",
    )
    save(f, dest / "label-ranking.png")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--summary", type=Path, default=Path("evidence/public-bench/summary.json"))
    p.add_argument("--out", type=Path, default=Path("figures"))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    style()
    s = json.loads(args.summary.read_text())
    for draw in (benchmark, lengths, latency, format_check):
        draw(s, args.out)


if __name__ == "__main__":
    main()
