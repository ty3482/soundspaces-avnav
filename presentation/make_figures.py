"""Figures for the Dec 10 talk. Numbers come from study/final_table.py (single source).

Usage: <python with matplotlib> presentation/make_figures.py --fonts DIR --out DIR
Writes ablation.png (never-heard ablation ladder, Replica and MP3D, test SPL).
"""

import argparse
import statistics as st
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from study.final_table import LADDERS, RUNS, interval, per_seed  # noqa: E402

INK, SOFT, LINE, PAGE = "#1B1B17", "#55524A", "#E2DED5", "#FCFBF9"
STEPS = ["#B2B1AB", "#8DC1EC", "#3D97DF", "#0077D0"]
BEST_PUBLISHED = {"Replica": 63.3, "MP3D": 52.2}  # ASGF-Nav (arXiv 2604.02389), never-heard test SPL
LABELS = ["AV-Nav\n(retrained)", "+ two-ear\ncues", "+ map &\nbigger memory", "+ exploration\ntuned on validation"]
TITLES = {"Replica": "Replica", "MP3D": "Matterport3D"}


def ladder(column):
    values, deltas, prev = [], [], None
    for _, cols in LADDERS["unheard"]:
        results, split, config, seeds = cols[column]
        got, missing = per_seed(RUNS, results, config, seeds.split(), split)
        if missing:
            raise SystemExit(f"missing results for {config}: {missing}")
        spl = {s: v[0] for s, v in got.items()}
        values.append(st.mean(spl.values()))
        if prev is None:
            deltas.append(None)
        elif prev[0] == (results, config):
            deltas.append((0.0, 0.0))
        else:
            common = sorted(set(spl) & set(prev[1]))
            deltas.append(interval([spl[s] - prev[1][s] for s in common]))
        prev = ((results, config), spl)
    return values, deltas


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fonts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    for f in a.fonts.glob("IBMPlexSans-*.ttf"):
        font_manager.fontManager.addfont(str(f))
    plt.rcParams.update({"font.family": "IBM Plex Sans", "font.size": 26, "text.color": INK,
                         "axes.labelcolor": SOFT, "xtick.color": INK, "ytick.color": SOFT,
                         "axes.edgecolor": LINE, "figure.facecolor": PAGE, "axes.facecolor": PAGE})
    fig, ax = plt.subplots(figsize=(16.64, 5.6))
    colors = {"Replica": "#0077D0", "MP3D": "#DF6815"}
    width, report = 0.36, {}
    for k, column in enumerate(("Replica", "MP3D")):
        values, deltas = ladder(column)
        report[column] = (values, deltas)
        xs = [i + (k - 0.5) * (width + 0.04) for i in range(len(values))]
        ax.bar(xs, values, width=width, color=colors[column], zorder=2)
        for x, v, d in zip(xs, values, deltas):
            ax.text(x, v - 2.0, f"{v:.1f}", ha="center", va="top", fontsize=26, fontweight="semibold",
                    color="white", zorder=4)
            if d is not None:
                text, color = (f"+{d[0]:.1f}", colors[column]) if d[0] > 0 else ("+0", SOFT)
                ax.text(x, v + 1.4, text, ha="center", va="bottom", fontsize=26, fontweight="semibold",
                        color=color, zorder=4,
                        bbox=dict(boxstyle="square,pad=0.05", facecolor=PAGE, edgecolor="none"))
        best = BEST_PUBLISHED[column]
        ax.axhline(best, color=colors[column], linestyle=(0, (5, 4)), linewidth=2.2, zorder=1, alpha=0.9)
        ax.text(-0.42, best + 1.0, f"best published {best:.1f}", ha="left", va="bottom", fontsize=26,
                color=colors[column], zorder=4)
    ax.set_xticks(range(len(LABELS)), LABELS, fontsize=26, linespacing=1.05)
    ax.tick_params(axis="x", length=0, pad=10)
    ax.set_yticks([])
    ax.set_ylim(0, 84)
    ax.set_xlim(-0.5, len(LABELS) - 0.5)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(LINE)
    ax.spines["bottom"].set_linewidth(2)
    handles = [matplotlib.patches.Patch(color=c, label=TITLES[n]) for n, c in colors.items()]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 1.12), ncol=2, frameon=False,
              fontsize=26, handlelength=1.0, handleheight=1.0, columnspacing=1.6)
    fig.tight_layout()
    a.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out / "ablation.png", dpi=200, facecolor=PAGE)
    for column, (values, deltas) in report.items():
        print(column, [round(v, 1) for v in values],
              [None if d is None else (round(d[0], 1), round(d[1], 1)) for d in deltas])


if __name__ == "__main__":
    main()
