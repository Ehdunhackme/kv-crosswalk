"""Show paired outcomes for the small query-aware cache refresh test."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from research.plot import save, setup
from research.plot_full import DIRECTIONS


def main():
    folder = Path("figures/research-v2")
    data = json.loads((folder / "quick-anchor.json").read_text())
    labels = [
        ("ruler_niah_multikey_3_4096", "UUID · 4k", 4),
        ("ruler_niah_multikey_3_16384", "UUID · 16k", 8),
        ("ruler_niah_multikey_2_16384", "Number · 16k", 4),
        ("hotpot", "HotpotQA · F1", 8),
    ]
    styles = [
        ("joint", "Joint map", "#4D5863", "s"),
        ("refresh", "Map + local repair", "#006BA5", "o"),
    ]
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.9))
    for i, (d, label) in enumerate(DIRECTIONS):
        ax = axes[i]
        ax.set_title(label, pad=8)
        ax.set_xlim(-4, 104)
        ax.set_ylim(3.54, -0.54)
        ax.set_yticks(range(4), [t + f"  (n={n})" if not i else "" for _, t, n in labels])
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel("Score (0–100)")
        ax.tick_params(axis="y", length=0, pad=7)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", lw=0.55, color="#DDE1E5")
        for y, (task, _, count) in enumerate(labels):
            b = data["directions"][d]["summary"][task]
            if b["n"] != count:
                raise ValueError("Unexpected case count")
            if y % 2:
                ax.axhspan(y - 0.5, y + 0.5, color="#F3F6F8", zorder=-1)
            for (arm, _, color, marker), delta in zip(styles, [-0.145, 0.145]):
                r = b[arm]
                ax.hlines(y + delta, r["lo"], r["hi"], color=color, lw=1.25)
                ax.plot(
                    r["score"],
                    y + delta,
                    marker=marker,
                    ls="none",
                    color=color,
                    ms=5.5,
                    mec="white",
                    mew=0.4,
                )
    handles = [Line2D([], [], label=n, marker=m, color=c, ls="none") for _, n, c, m in styles]
    fig.legend(handles=handles, ncol=2, frameon=False, loc="upper center", handletextpad=0.3)
    fig.subplots_adjust(left=0.23, right=0.978, top=0.746, bottom=0.188, wspace=0.14)
    save(fig, folder, "quick-anchor")


if __name__ == "__main__":
    main()
