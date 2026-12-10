"""Figures of the final report (2026-12-10).

fig_trace.pdf: three steps of one real test episode (Replica unheard, final localise-then-plan configuration, seed 101 acting),
  from the per-step dump of `study.demo_cases rollout --internals` (commit 7ecee8a, job 30795440,
  /gpfs/scratch/th3482/projects/soundspaces_avnav/runs/demo-trace-v1/job.sh). Exploratory re-run for illustration only.
fig_ladder.pdf: the unheard ablation ladder; numbers are README Section 2 (study/final_table.py).
Usage: python make_figures_final.py [ROLLOUT_PKL]
"""
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).parent / "figures"
PKL = sys.argv[1] if len(sys.argv) > 1 else \
    "/gpfs/scratch/th3482/projects/soundspaces_avnav/runs/demo-trace-v1/rollouts/ours/frl_apartment_4-15754.pkl"
BLUE, ORANGE, GREY, RED, GREEN = "#2f6fb5", "#d9822b", "#8d867a", "#c0392b", "#3d8b5f"
plt.rcParams.update({"font.size": 7, "font.family": "serif", "pdf.fonttype": 42})


def trace():
    d = pickle.load(open(PKL, "rb"))
    steps = [s for s in d["steps"] if "internals" in s]
    n = len(steps)
    first = steps[0]["internals"]["pose"]
    ox, oz = first["origin"]
    cell = first["cell"]
    graph = np.asarray(d["graph"])
    gx, gz = float(d["goal"][0]), float(d["goal"][2])
    xs = [s["internals"]["pose"]["x"] for s in steps]
    zs = [s["internals"]["pose"]["z"] for s in steps]
    pad = 1.5
    x0, x1 = min(graph[:, 0].min(), min(xs)) - pad, max(graph[:, 0].max(), max(xs)) + pad
    z0, z1 = min(graph[:, 2].min(), min(zs)) - pad, max(graph[:, 2].max(), max(zs)) + pad
    picks = [1, max(2, n // 3), n - 1]
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 6.9 / 3 * (z1 - z0) / (x1 - x0) + 0.45))
    for ax, k in zip(axes, picks):
        it = steps[k]["internals"]
        b = np.asarray(it["belief"], dtype=np.float32)
        p = np.exp(b) ** 0.3
        half = b.shape[0] // 2
        ext = (ox - (half + 0.5) * cell, ox + (half + 0.5) * cell, oz + (half + 0.5) * cell, oz - (half + 0.5) * cell)
        ax.imshow(p.T, extent=ext, cmap="Blues", vmin=0, vmax=1.6, origin="upper", interpolation="nearest", zorder=0)
        ax.scatter(graph[:, 0], graph[:, 2], s=1.2, c="#b9b3a7", linewidths=0, zorder=1)
        ob = np.asarray(it["obstacle"], dtype=float).reshape(-1, 2)
        if len(ob):
            ax.scatter(ox + ob[:, 0] * cell, oz + ob[:, 1] * cell, s=9, marker="s", c=RED, alpha=0.55, linewidths=0, zorder=2)
        ax.plot(xs[:k + 1], zs[:k + 1], color=BLUE, lw=1.4, zorder=4)
        if it["path"]:
            path = np.asarray(it["path"], dtype=float)
            ax.plot(ox + path[:, 0] * cell, oz + path[:, 1] * cell, color="k", lw=0.8, ls=(0, (2, 2)), zorder=3)
        ex, ez = it["estimate"]
        ax.scatter([ex], [ez], marker="x", c="k", s=28, linewidths=1.2, zorder=6)
        ax.scatter([gx], [gz], marker="*", c=ORANGE, s=70, edgecolors="white", linewidths=0.5, zorder=5)
        ax.scatter([xs[0]], [zs[0]], marker="s", facecolors="none", edgecolors="k", s=18, linewidths=0.8, zorder=5)
        h = np.deg2rad(it["pose"]["heading"])
        ax.annotate("", xy=(xs[k] + 0.9 * np.cos(h), zs[k] + 0.9 * np.sin(h)), xytext=(xs[k], zs[k]),
                    arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.2), zorder=7)
        err = float(np.hypot(ex - gx, ez - gz))
        ax.set_title(f"step {k} of {n}: estimate error {err:.1f} m", fontsize=7.5)
        ax.set_xlim(x0, x1)
        ax.set_ylim(z1, z0)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#999999")
            sp.set_linewidth(0.5)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.92, bottom=0.01, wspace=0.03)
    fig.savefig(OUT / "fig_trace.pdf")
    print("trace", d["key"], "steps", n, "success", d["success"], "spl", round(d["spl"], 3), "picks", picks)


def ladder():
    names = ["AV-Nav (retrained)", "+ binaural cues", "+ map, 2-layer GRU", "+ entropy on val.", "+ goal head", "+ localise & plan"]
    rep = [42.6, 59.9, 72.4, 72.4, 78.1, 90.2]
    mp = [23.2, 36.6, 50.0, 65.3, 65.2, 78.1]
    y = np.arange(len(names))[::-1]
    fig, ax = plt.subplots(figsize=(3.3, 2.25))
    ax.barh(y + 0.19, rep, 0.36, color=BLUE, label="Replica")
    ax.barh(y - 0.19, mp, 0.36, color=GREY, label="MP3D")
    for yy, a, b in zip(y, rep, mp):
        ax.text(a + 1, yy + 0.19, f"{a:.1f}", va="center", fontsize=6.5, bbox=dict(fc="white", ec="none", pad=0.4), zorder=5)
        ax.text(b + 1, yy - 0.19, f"{b:.1f}", va="center", fontsize=6.5, bbox=dict(fc="white", ec="none", pad=0.4), zorder=5)
    ax.axvline(63.3, color=BLUE, ls=":", lw=0.9)
    ax.axvline(52.2, color=GREY, ls=":", lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlim(0, 104)
    ax.set_xlabel("test SPL (dotted: best published)")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=6.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig_ladder.pdf")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    ladder()
    trace()
