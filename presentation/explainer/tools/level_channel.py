"""Explainer figure: how the level-difference channel of the spatial map is built (real data,
Replica apartment_1 episode 6808 from runs/demo-trace-v1). Left: each visited cell keeps the level
(dB) heard there. Middle / right: the channel the network receives at two steps, (level then -
level now) / 10, egocentric (agent at the centre, facing up)."""
import pickle, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "final_report" / "figs"))
import style as S
from style import plt
from matplotlib.colors import LinearSegmentedColormap

ROLL = "/gpfs/scratch/th3482/projects/soundspaces_avnav/runs/demo-trace-v1/rollouts/ours/apartment_1-6808.pkl"
OUT = Path(__file__).resolve().parents[1] / "figs" / "level_channel.png"
T1, T2 = 16, 30
d = pickle.load(open(ROLL, "rb"))
st = [s for s in d["steps"] if "internals" in s]
g = np.array([d["goal"][0], d["goal"][2]])
pos = np.array([[s["internals"]["pose"]["x"], s["internals"]["pose"]["z"]] for s in st])
lev = np.array([s["internals"]["pose"]["level"] for s in st])
DIV = LinearSegmentedColormap.from_list("div", [S.BLUE, "#f4f1ea", S.ORANGE])

fig = plt.figure(figsize=(11.0, 5.0))
# ---- left: world view at T1, level remembered per cell
ax = fig.add_axes([0.01, 0.17, 0.34, 0.62])
graph = np.asarray(d["graph"])[:, [0, 2]]
S.floor(ax, graph, res=0.05)
mem = {}
for t in range(T1 + 1):
    mem[tuple(np.round(pos[t], 2))] = lev[t]          # later visits overwrite
vals = np.array(list(mem.values()))
norm = plt.Normalize(vals.min(), vals.max())
cm = plt.get_cmap("Greys")
for (x, z), L in mem.items():
    ax.add_patch(plt.Rectangle((x - 0.24, z - 0.24), 0.48, 0.48, fc=plt.get_cmap("YlOrBr")(0.15 + 0.7 * norm(L)), ec="white", lw=0.6, zorder=3))
    ax.text(x, z, f"{L:.1f}", ha="center", va="center", fontsize=6.0, zorder=4, color=S.INK)
ax.plot(pos[:T1 + 1, 0], pos[:T1 + 1, 1], color=S.BLUE, lw=1.0, alpha=0.5, zorder=2.5)
S.source(ax, *g, r=0.45, size=30, arcs=2, both=True, zorder=6)
h = np.deg2rad(st[T1]["internals"]["pose"]["heading"])
S.agent(ax, *(pos[T1] + 0.42 * np.array([np.cos(h), np.sin(h)])), np.cos(h), np.sin(h), length=0.30, zorder=7)
box = np.r_[pos[:T2 + 1], [g]]
lo, hi = box.min(0) - 0.9, box.max(0) + 0.9
ax.set_xlim(lo[0], hi[0]); ax.set_ylim(hi[1], lo[1]); ax.set_aspect("equal"); ax.axis("off")
fig.text(0.015, 0.93, "(1) Each visited cell keeps the level heard there (dB)", fontsize=9, fontweight="bold", color=S.INK)
fig.text(0.015, 0.875, f"Real episode, step t = {T1}. Level now: {lev[T1]:.1f} dB. Arrow = agent, orange = source.", fontsize=7.5, color=S.GREY)
S.scale_bar(ax, lo[0] + 0.4, hi[1] - 0.35, size=6.5)


def ego(ax, t, title):
    m = np.asarray(st[t]["internals"]["map"], float)
    c, k = 15, 6
    vis, L = m[0][c - k:c + k + 1, c - k:c + k + 1], m[2][c - k:c + k + 1, c - k:c + k + 1]
    show = np.where(vis > 0, L, np.nan)
    ax.imshow(np.full_like(show, 0), cmap="Greys", vmin=0, vmax=8, extent=(-0.5, 2 * k + 0.5, 2 * k + 0.5, -0.5))
    im = ax.imshow(show, cmap=DIV, vmin=-2, vmax=2, extent=(-0.5, 2 * k + 0.5, 2 * k + 0.5, -0.5))
    for i in range(2 * k + 1):
        for j in range(2 * k + 1):
            if vis[i, j] > 0 and (i, j) != (k, k):      # the agent's own cell is 0 by definition
                ax.text(j, i, f"{L[i, j]:+.2f}", ha="center", va="center", fontsize=5.6,
                        color="white" if abs(L[i, j]) > 1.1 else S.INK)
    for v in np.arange(-0.5, 2 * k + 1, 1):
        ax.axhline(v, color="white", lw=0.5); ax.axvline(v, color="white", lw=0.5)
    ax.add_patch(plt.Polygon([[k, k - 0.46], [k - 0.36, k + 0.36], [k + 0.36, k + 0.36]], fc="none", ec=S.INK, lw=1.2, zorder=5))
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(S.HAIR)
    return im


ax2 = fig.add_axes([0.40, 0.17, 0.27, 0.62])
ego(ax2, T1, "")
fig.text(0.40, 0.93, f"(2) Channel the network gets at t = {T1}", fontsize=9, fontweight="bold", color=S.INK)
fig.text(0.40, 0.875, f"(level then − level now) / 10, clipped to ±3.\nTriangle = agent (always centre, facing up; its cell is 0).\nAll cells within 3 dB of now: not much closer yet.", fontsize=7.5, color=S.GREY, va="top")
ax3 = fig.add_axes([0.71, 0.17, 0.27, 0.62])
im = ego(ax3, T2, "")
fig.text(0.71, 0.93, f"(3) Same channel at t = {T2}, {np.hypot(*(pos[T2] - g)):.1f} m from the source", fontsize=9, fontweight="bold", color=S.INK)
fig.text(0.71, 0.875, f"Level now {lev[T2]:.1f} dB. Every old cell is re-referenced\nto this new level: the trail behind is up to 17 dB\nquieter, i.e. 'I am getting closer'.", fontsize=7.5, color=S.GREY, va="top")
cax = fig.add_axes([0.40, 0.085, 0.58, 0.02])
cb = fig.colorbar(im, cax=cax, orientation="horizontal")
cb.set_label("unit: 10 dB.   Blue: that cell was quieter than here (I came closer).   Orange: louder (I moved away).   Grey: never visited.",
             fontsize=7.5, labelpad=3)
cb.ax.tick_params(labelsize=6.5)
fig.text(0.015, 0.03, "Panels (2) and (3): central 13 x 13 of the 31 x 31 map,\none cell = 0.5 m. Data: Replica apartment_1, episode 6808.", fontsize=7, color=S.GREY)
fig.savefig(OUT, dpi=200, facecolor="white")
print("wrote", OUT, "levels t=0..", T2, np.round(lev[:T2 + 1], 1).tolist())
