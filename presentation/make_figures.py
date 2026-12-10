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
from study.final_table import LADDERS, OURS_LOC, RUNS, interval, per_seed  # noqa: E402

INK, SOFT, LINE, PAGE = "#1B1B17", "#55524A", "#E2DED5", "#FCFBF9"
STEPS = ["#B2B1AB", "#8DC1EC", "#3D97DF", "#0077D0"]
BEST_PUBLISHED = {"Replica": 63.3, "MP3D": 52.2}  # ASGF-Nav (arXiv 2604.02389), never-heard test SPL
LABELS = ["AV-Nav (retrained)", "+ two-ear cues", "+ map & bigger memory", "+ less random policy",
          "+ goal head", "+ localise & plan"]
TITLES = {"Replica": "Replica", "MP3D": "Matterport3D"}


def ladder(column):
    """Mean test SPL per row and, per step, (difference of the shown means, paired 95% CI
    half-width over the seeds shared with the row above). Rows can have different seed sets
    (Replica: 5 seeds up to the map row, 3 for the goal-head rows), so the label shows the
    difference of the shown means and the colour shows whether the paired CI excludes 0."""
    values, deltas, prev = [], [], None
    # The slide keeps six steps: rows defined for both datasets, the last ("+ localise & plan") at the final
    # configuration, whose planner map includes the wall edges added on 2026-12-10 (Replica only; README finding 10).
    rows = [cols for _, cols in LADDERS["unheard"] if "MP3D" in cols]
    rows[-1] = {**rows[-1], "Replica": OURS_LOC["Replica unheard"]}
    for cols in rows:
        results, split, config, seeds = cols[column]
        got, missing = per_seed(RUNS, results, config, seeds.split(), split)
        if missing:
            raise SystemExit(f"missing results for {config}: {missing}")
        spl = {s: v[0] for s, v in got.items()}
        values.append(st.mean(spl.values()))
        if prev is None:
            deltas.append(None)
        elif prev[0] == (results, config):
            deltas.append((0.0, 0.0, 0.0))
        else:
            common = sorted(set(spl) & set(prev[1]))
            _, half = interval([spl[s] - prev[1][s] for s in common])
            paired = st.mean(spl[s] - prev[1][s] for s in common)
            deltas.append((st.mean(spl.values()) - st.mean(prev[1].values()), half, paired))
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
                         "figure.facecolor": PAGE, "axes.facecolor": PAGE})
    # Canvas = the slide box (1664 x 560 px); 26 pt = 36 px on the slide, 22 pt = 30 px.
    W, H = 1664, 560
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    # OFF shifts the whole drawing right and RIGHT reserves room for the last delta label, so the
    # content (labels to the rightmost delta) sits centred in the slide box
    OFF, RIGHT = 72, 8
    label_w, gap, top, bottom = 400, 72, 66, 56
    panel_w = (W - OFF - RIGHT - label_w - gap) / 2
    rows = len(LABELS)
    row_h = (H - top - bottom) / rows
    # blue = ours everywhere in the talk (video, table, KPI cards); grey = AV-Nav
    colors = {"Replica": "#0077D0", "MP3D": "#0077D0"}
    base_grey = "#B9B4A9"
    for i, text in enumerate(LABELS):
        y = H - top - (i + 0.5) * row_h
        fig.text(OFF / W, y / H, text.replace("\n", " "), ha="left", va="center", fontsize=26,
                 color=INK if i else SOFT)
    report, xmax = {}, 104
    for k, column in enumerate(("Replica", "MP3D")):
        values, deltas = ladder(column)
        report[column] = (values, deltas)
        x0 = OFF + label_w + k * (panel_w + gap)
        ax = fig.add_axes([x0 / W, bottom / H, panel_w / W, (H - top - bottom) / H])
        ax.set_xlim(0, xmax)
        ax.set_ylim(rows - 0.5, -0.5)
        ax.axis("off")
        bar_h = 0.62
        for i, (v, d) in enumerate(zip(values, deltas)):
            ax.barh(i, v, height=bar_h, color=base_grey if i == 0 else colors[column], zorder=2)
            ax.text(v - 1.2, i, f"{v:.1f}", ha="right", va="center", fontsize=26, fontweight="semibold",
                    color="white", zorder=4)
            if d is not None:
                # azure = paired 95% CI above 0; grey = within seed noise (or the same configuration)
                sig = d[1] == d[1] and abs(d[2]) > d[1]
                text = "+0" if d[:2] == (0.0, 0.0) else f"{d[0]:+.1f}".replace("-", "\u2212")
                color = colors[column] if sig else SOFT
                ax.text(v + 1.4, i, text, ha="left", va="center", fontsize=26, fontweight="semibold",
                        color=color, zorder=5,
                        bbox=dict(boxstyle="square,pad=0.12", facecolor=PAGE, edgecolor="none"))
        best = BEST_PUBLISHED[column]
        ax.plot([best, best], [-0.5, rows - 0.5], color=INK, linestyle=(0, (4, 4)), linewidth=2,
                alpha=0.6, zorder=1)
        fig.text((x0 + best / xmax * panel_w) / W, 6 / H, f"best published {best:.1f}", ha="center",
                 va="bottom", fontsize=26, color=SOFT)
        fig.text(x0 / W, (H - 8) / H, TITLES[column], ha="left", va="top", fontsize=26,
                 fontweight="bold", color=INK)
    a.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out / "ablation.png", dpi=200, facecolor=PAGE)
    for column, (values, deltas) in report.items():
        print(column, [round(v, 1) for v in values],
              [None if d is None else tuple(round(x, 1) for x in d) for d in deltas],
              f"total +{100 * (values[-1] / values[0] - 1):.1f}%")


if __name__ == "__main__":
    main()
