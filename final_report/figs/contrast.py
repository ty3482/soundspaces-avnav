"""AV-Nav baseline vs our agent on the 16 sampled Replica unheard-sound test episodes (demo-cases-v3)."""
import glob, os, pickle
from collections import Counter
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import style as S
import trace_fig as T

R = "/gpfs/scratch/th3482/projects/soundspaces_avnav/runs/demo-cases-v3/rollouts/"
OUT = Path(__file__).resolve().parents[1] / "figures" / "fig_contrast.pdf"
W, NC, GAP = T.W, 4, 0.10
CW, CH, HEAD, RGAP, LEG = (T.W - 3 * 0.10) / 4, 1.18, 0.40, 0.11, 0.24
SOUND = {"birds6": "birds", "person_10": "person", "person_11": "person", "engine_4": "engine"}

names = sorted(set(map(os.path.basename, glob.glob(R + "ours/*.pkl"))) & set(map(os.path.basename, glob.glob(R + "avnav/*.pkl"))))
eps = [(n[:-4], pickle.load(open(R + "ours/" + n, "rb")), pickle.load(open(R + "avnav/" + n, "rb"))) for n in names]
NR = int(np.ceil(len(eps) / NC))
H = LEG + NR * (HEAD + CH) + (NR - 1) * RGAP + 0.02
fig = plt.figure(figsize=(W, H))
ov = fig.add_axes([0, 0, 1, 1]); ov.set_xlim(0, W); ov.set_ylim(0, H); ov.axis("off"); ov.set_zorder(20); ov.patch.set_alpha(0)
rend = fig.canvas.get_renderer()
width = lambda t: t.get_window_extent(rend).width / fig.dpi
nsteps = lambda ep: len(ep["steps"]) - 1                      # steps[0] is the start observation
result = lambda ep: f"SPL {ep['spl']:.2f}" if ep["success"] else "fails"


def track(ep, rot):
    return T.turn(np.array([s["position"] for s in ep["steps"]])[:, [0, 2]], rot)


for i, (name, o, a) in enumerate(eps):
    r, c = divmod(i, NC)
    scene, epi = name.rsplit("-", 1)
    rot = int(scene.startswith("frl"))
    x0 = c * (CW + GAP)
    top = H - 0.02 - r * (HEAD + CH + RGAP)
    ax, box = T.card(fig, x0, top - HEAD - CH, CW, CH, H)
    guv = T.turn(np.asarray(o["graph"])[:, [0, 2]], rot)
    lo, hi = T.extent(guv, CW, CH)
    S.floor(ax, guv, res=0.06)
    # the baseline revisits the same cells many times: edge width grows with the number of traversals
    pa = track(a, rot)
    edges = Counter()
    for p, q in zip(pa[:-1], pa[1:]):
        if np.hypot(*(p - q)) > 1e-6:
            edges[tuple(sorted((tuple(p.round(3)), tuple(q.round(3)))))] += 1
    for (p, q), n in edges.items():
        ax.plot([p[0], q[0]], [p[1], q[1]], color=S.DGREY, lw=0.7 + 0.45 * np.log2(n), alpha=0.8, solid_capstyle="round", zorder=3)
    ax.scatter(*pa[-1], s=13, marker="o", facecolors=S.DGREY, edgecolors="white", linewidths=0.6, zorder=6)
    po = track(o, rot)
    ax.plot(po[:, 0], po[:, 1], color="white", lw=2.8, solid_capstyle="round", solid_joinstyle="round", zorder=4)
    ax.plot(po[:, 0], po[:, 1], color=S.BLUE, lw=1.5, solid_capstyle="round", solid_joinstyle="round", zorder=5)
    ax.scatter(*po[-1], s=13, marker="o", facecolors=S.BLUE, edgecolors="white", linewidths=0.6, zorder=6.5)
    S.start(ax, *T.turn(np.asarray(o["start"])[[0, 2]], rot), size=14)
    S.source(ax, *T.turn(np.asarray(o["goal"])[[0, 2]], rot), r=0.42, size=18, both=True)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(hi[1], lo[1]); ax.set_aspect("auto")
    if i == 0:
        S.scale_bar(ax, lo[0] + 0.6, hi[1] - 0.6, length=2.0, label="2 m", size=5.6)
    # header: episode, then one line per agent
    y1, y2, y3 = top - 0.105, top - 0.225, top - 0.335
    t = ov.text(x0 + 0.01, y1, f"{scene} · {SOUND.get(o['sound'], o['sound'])}", fontsize=6.8, fontweight="bold", color=S.INK, va="baseline")
    ov.text(x0 + CW - 0.01, y1, f"#{epi}", fontsize=5.8, color=S.GREY, ha="right", va="baseline")
    for y, col, lw, who, ep in ((y2, S.DGREY, 1.5, "AV-Nav", a), (y3, S.BLUE, 1.5, "Ours", o)):
        ov.plot([x0 + 0.015, x0 + 0.145], [y + 0.028, y + 0.028], color=col, lw=lw, solid_capstyle="round")
        tw = ov.text(x0 + 0.20, y, who, fontsize=6.3, color=S.INK, va="baseline")
        ov.text(x0 + 0.55, y, f"{nsteps(ep)} steps", fontsize=6.3, color=S.INK, va="baseline")
        ov.text(x0 + CW - 0.01, y, result(ep), fontsize=6.3, ha="right", va="baseline",
                color=S.INK if ep["success"] else S.RED, fontweight="bold" if ep["success"] else "normal")

hs = [Line2D([], [], color=S.DGREY, lw=1.6, alpha=0.8, label="AV-Nav baseline (thicker = walked more often)"),
      Line2D([], [], color=S.BLUE, lw=1.5, label="ours"),
      Line2D([], [], marker="o", ls="", mfc=S.INK, mec="white", ms=4.2, label="where the episode ends"),
      Line2D([], [], marker="s", ls="", mfc="white", mec=S.INK, ms=3.8, mew=0.75, label="start"),
      Line2D([], [], marker="o", ls="", mfc=S.ORANGE, mec="white", ms=5, label="sound source"),
      Line2D([], [], marker="s", ls="", mfc=S.FLOOR, mec=S.FLOOR_EDGE, mew=0.5, ms=6, label="floor")]
fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, -0.004), ncol=len(hs), frameon=False, fontsize=6.3,
           handlelength=1.5, columnspacing=1.5, handletextpad=0.45, borderpad=0.2)
fig.savefig(OUT, dpi=300)
so = [o["success"] for _, o, _ in eps]; sa = [a["success"] for _, _, a in eps]
print(len(eps), "ours succ", sum(so), "avnav succ", sum(sa),
      "SPL ours %.3f avnav %.3f" % (np.mean([o["spl"] for _, o, _ in eps]), np.mean([a["spl"] for _, _, a in eps])))
