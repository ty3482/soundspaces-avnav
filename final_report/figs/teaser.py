"""Page-1 teaser (fig_teaser.pdf), one column wide.
(a) One Replica never-heard test episode from above, the retrained AV-Nav baseline and our agent side by side.
(b) Test SPL of the best published method vs. ours on the four benchmark columns, with the difference.
Numbers in (a) are read from the recorded rollouts (demo-cases-v3); numbers in (b) are those of Table 2."""
import pickle
from collections import Counter
from pathlib import Path
import numpy as np
import style as S
from style import plt

ROLL = Path("/gpfs/scratch/th3482/projects/soundspaces_avnav/runs/demo-cases-v3/rollouts")
EP = "apartment_1-30493.pkl"
OUT = Path(__file__).resolve().parents[1] / "figures" / "fig_teaser.pdf"
W = 3.25
L, R = 0.02, 0.02                       # outer margins (in)
GAP = 0.08                              # gap between the two maps
PW = (W - L - R - GAP) / 2              # map panel width

ours = pickle.load(open(ROLL / "ours" / EP, "rb"))
base = pickle.load(open(ROLL / "avnav" / EP, "rb"))
graph = np.asarray(ours["graph"])[:, [0, 2]]
lo, hi = graph.min(0) - 0.55, graph.max(0) + np.array([0.95, 0.55])   # room for the source's sound arcs on the right
PH = PW * (hi[1] - lo[1]) / (hi[0] - lo[0])

# vertical layout, top to bottom (in)
TAG_A, HEAD, MAPS = 0.0, 0.30, PH
BH, BHEAD, BAXIS = 1.00, 0.20, 0.30
SEP = 0.30                                # key line + rule between the two halves
H = 0.04 + HEAD + MAPS + SEP + BHEAD + BH + BAXIS
fig = plt.figure(figsize=(W, H))
ov = fig.add_axes([0, 0, 1, 1]); ov.set_xlim(0, W); ov.set_ylim(0, H); ov.axis("off"); ov.set_zorder(5); ov.patch.set_alpha(0)
YM = H - 0.04 - HEAD - MAPS              # bottom of the maps

def track(ep):
    return np.array([s["position"] for s in ep["steps"]])[:, [0, 2]]

g = np.array([ours["goal"][0], ours["goal"][2]], float)
st = track(ours)[0]
for c, (ep, name, col) in enumerate(((base, "AV-Nav baseline", S.DGREY), (ours, "Ours", S.BLUE))):
    x0 = L + c * (PW + GAP)
    ax = fig.add_axes([x0 / W, YM / H, PW / W, PH / H])
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(hi[1], lo[1]); ax.set_aspect("equal"); ax.axis("off")
    S.floor(ax, graph, res=0.05)
    p = track(ep)
    if ep is base:
        # the baseline walks the same stretches many times: line width grows with the number of traversals
        edges = Counter()
        for a, b in zip(p[:-1], p[1:]):
            if not np.allclose(a, b):
                edges[tuple(sorted((tuple(a.round(2)), tuple(b.round(2)))))] += 1
        for (a, b), n in edges.items():
            ax.plot([a[0], b[0]], [a[1], b[1]], color=S.DGREY, lw=0.6 + 0.45 * np.log2(n), alpha=0.85,
                    solid_capstyle="round", zorder=3)
    else:
        ax.plot(p[:, 0], p[:, 1], color="white", lw=3.0, solid_capstyle="round", solid_joinstyle="round", zorder=4)
        ax.plot(p[:, 0], p[:, 1], color=S.BLUE, lw=1.7, solid_capstyle="round", solid_joinstyle="round", zorder=5)
    S.source(ax, *g, r=0.40, size=24, arcs=2, both=True, zorder=6)
    ax.scatter(*st, marker="o", s=20, facecolors="white", edgecolors=S.INK, linewidths=0.9, zorder=8)
    if c == 0:
        S.scale_bar(ax, hi[0] - 2.45, hi[1] - 0.45, size=5.6)
    # two-line header: who, then what happened
    n = len(ep["steps"]) - 1
    yh = H - 0.04
    ov.text(x0 + 0.02, yh - 0.005, name, fontsize=7.2, fontweight="bold", color=col, va="top")
    res = f"{n} steps, never stops" if not ep["success"] else f"{n} steps, SPL {ep['spl']:.2f}"
    ov.text(x0 + 0.02, yh - 0.155, res, fontsize=6.3, color=S.RED if not ep["success"] else S.INK, va="top")

# marker key shared by both maps, on one line under them
ky = YM - 0.085
kx = L + 0.02
ov.scatter([kx + 0.03], [ky], marker="o", s=14, facecolors="white", edgecolors=S.INK, linewidths=0.8)
ov.text(kx + 0.09, ky, "start", fontsize=5.8, color=S.INK, va="center")
ov.scatter([kx + 0.42], [ky], s=16, c=S.ORANGE, edgecolors="white", linewidths=0.5)
ov.text(kx + 0.48, ky, "sound source (never heard in training)", fontsize=5.8, color=S.INK, va="center")
ov.text(W - R - 0.02, ky, "thicker grey = walked more often", fontsize=5.8, color=S.GREY, va="center", ha="right")
# ---------------------------------------------------------------- (b) best published vs ours
LBL, DCOL = 1.02, 0.40                   # label column and delta column widths (in)
AX0 = L + LBL
AXW = W - R - DCOL - AX0
YB = BAXIS
ov.plot([L, W - R], [YM - 0.20, YM - 0.20], color=S.HAIR, lw=0.5)
axb = fig.add_axes([AX0 / W, YB / H, AXW / W, BH / H])
rows = [("Replica", "unheard", "ASGF-Nav", 63.3, 90.2),
        ("MP3D", "unheard", "ASGF-Nav", 52.2, 78.1),
        ("MP3D", "heard", "ORAN", 73.7, 77.2),
        ("Replica", "heard", "TDGP", 89.2, 88.6)]
for i, (ds, task, meth, pub, us) in enumerate(rows):
    axb.axhline(i, color=S.HAIR, lw=0.45, zorder=0)
    axb.plot([pub, us], [i, i], color=S.BLUE_L, lw=2.4, solid_capstyle="butt", zorder=2)
    axb.scatter([pub], [i], s=19, facecolors="none" if us < pub else "white", edgecolors=S.DGREY, linewidths=1.0, zorder=5 if us < pub else 3)
    axb.scatter([us], [i], s=24, facecolors=S.BLUE, edgecolors="white", linewidths=0.5, zorder=4)
    yi = YB + BH * (1 - (i + 0.5) / len(rows))       # row centre in inches
    ov.text(L + 0.02, yi + 0.045, ds, fontsize=6.6, fontweight="bold", color=S.INK, va="center")
    ov.text(L + 0.02, yi - 0.072, f"{task} · vs. {meth}", fontsize=5.5, color=S.GREY, va="center")
    d = us - pub
    if d > 0:
        ov.text(W - R - 0.02, yi, f"+{d:.1f}", fontsize=7, fontweight="bold", color=S.GREEN, ha="right", va="center")
    else:
        ov.text(W - R - 0.02, yi, f"tie", fontsize=6.4, color=S.GREY, ha="right", va="center")
axb.set_ylim(len(rows) - 0.5, -0.5); axb.set_xlim(45, 95)
axb.set_yticks([]); axb.set_xticks([50, 60, 70, 80, 90])
for sp in ("top", "right", "left"):
    axb.spines[sp].set_visible(False)
axb.spines["bottom"].set_color(S.INK)
axb.tick_params(axis="x", labelsize=6.0, colors=S.INK)
axb.set_xlabel("Test SPL (%)", fontsize=6.6, labelpad=1.5)
# header row of (b): key over the plot, column title over the delta column
hy = YB + BH + BHEAD / 2
ov.scatter([AX0 + 0.06], [hy], s=16, facecolors="white", edgecolors=S.DGREY, linewidths=0.9)
ov.text(AX0 + 0.12, hy, "best published", fontsize=5.8, color=S.INK, va="center")
ov.scatter([AX0 + 0.86], [hy], s=20, facecolors=S.BLUE, edgecolors="white", linewidths=0.5)
ov.text(AX0 + 0.92, hy, "ours", fontsize=5.8, color=S.INK, va="center")
ov.text(W - R - 0.02, hy, "gain", fontsize=5.8, color=S.GREY, ha="right", va="center")

fig.savefig(OUT, facecolor="white")
print("wrote", OUT, f"| H={H:.2f} in | ours {len(ours['steps']) - 1} steps SPL {ours['spl']:.2f} | baseline {len(base['steps']) - 1} steps success {base['success']}")
