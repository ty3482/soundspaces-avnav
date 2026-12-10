"""Trajectory gallery: AV-Nav vs ours on every episode present in both rollout dirs (demo-cases-v3)."""
import glob, os, pickle, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, Arc, Rectangle
from matplotlib.lines import Line2D

FD = "/gpfs/share/apps/latex/2019/texmf-dist/fonts/opentype/public/tex-gyre/"
for s in ["regular", "bold", "italic", "bolditalic"]:
    fm.fontManager.addfont(FD + f"texgyreheros-{s}.otf")
plt.rcParams.update({"font.family": "TeX Gyre Heros", "font.size": 7, "pdf.fonttype": 42})
BLUE, ORANGE, AVN, INK, FLOOR, HAIR, GREY = "#2f6fb5", "#d9822b", "#6b665e", "#1f1d1a", "#ece8df", "#cfc8bb", "#8d867a"
R = "/gpfs/scratch/th3482/projects/soundspaces_avnav/runs/demo-cases-v3/rollouts/"
OUT = "/gpfs/home/th3482/projects/soundspaces_avnav/final_report/figures/fig_contrast.pdf"
names = sorted(set(map(os.path.basename, glob.glob(R + "ours/*.pkl"))) & set(map(os.path.basename, glob.glob(R + "avnav/*.pkl"))))
eps = [(n, pickle.load(open(R + "ours/" + n, "rb")), pickle.load(open(R + "avnav/" + n, "rb"))) for n in names]
nc = 4; nr = int(np.ceil(len(eps) / nc))
fig = plt.figure(figsize=(6.875, 6.2))
top, bot, cw = 0.985, 0.05, 1.0 / nc
rh = (top - bot) / nr
nsteps = lambda ep: len(ep["steps"]) - 1  # steps[0] is the start observation

def xz(ep):
    p = np.array([s["position"] for s in ep["steps"]]); return p[:, 0], p[:, 2]

for i, (n, o, a) in enumerate(eps):
    r, c = divmod(i, nc)
    y0 = top - (r + 1) * rh
    ax = fig.add_axes([c * cw + 0.01, y0 + 0.005, cw - 0.02, rh - 0.072])
    ax.set_aspect("equal", adjustable="box"); ax.axis("off")
    g = o["graph"]; gx, gz = g[:, 0], g[:, 2]; h = 0.5
    for x, z in zip(gx, gz):
        ax.add_patch(FancyBboxPatch((x - .31, z - .31), .62, .62, boxstyle="round,pad=0,rounding_size=0.08", fc=HAIR, ec="none", zorder=1))
    for x, z in zip(gx, gz):
        ax.add_patch(Rectangle((x - .26, z - .26), .52, .52, fc=FLOOR, ec="none", zorder=2))
    ax_, az_ = xz(a)
    jit = np.random.default_rng(0).normal(0, 0.05, (len(ax_), 2))
    ax.plot(ax_ + jit[:, 0], az_ + jit[:, 1], color=AVN, lw=0.9, alpha=0.55, solid_joinstyle="round", zorder=3)
    ox, oz = xz(o)
    ax.plot(ox, oz, color="white", lw=2.6, solid_capstyle="round", solid_joinstyle="round", zorder=4)
    ax.plot(ox, oz, color=BLUE, lw=1.5, solid_capstyle="round", solid_joinstyle="round", zorder=5)
    ax.scatter([o["start"][0]], [o["start"][2]], s=14, fc="white", ec=INK, lw=0.8, zorder=7)
    G = o["goal"]
    for rr in (0.4, 0.65):
        for th in (0, 180):
            ax.add_patch(Arc((G[0], G[2]), 2 * rr, 2 * rr, theta1=th - 40, theta2=th + 40, color=ORANGE, lw=0.7, alpha=1.1 - rr, zorder=6))
    ax.scatter([G[0]], [G[2]], s=34, marker="*", fc=ORANGE, ec="white", lw=0.4, zorder=8)
    ax.set_xlim(gx.min() - .5, gx.max() + .5); ax.set_ylim(gz.max() + .5, gz.min() - .5)
    scene, epi = n[:-4].rsplit("-", 1)
    xc = c * cw + cw / 2; yt = top - r * rh
    fig.text(xc, yt, f"{scene} #{epi} · {o.get('sound', '?')}", ha="center", va="top", fontsize=7, color=INK)
    at = f"SPL {a['spl']:.2f}" if a["success"] else "fail"
    ot = f"SPL {o['spl']:.2f}" if o["success"] else "fail"
    fig.text(xc, yt - 0.016, f"AV-Nav: {nsteps(a)} steps, {at}", ha="center", va="top", fontsize=6, color=GREY)
    fig.text(xc, yt - 0.031, f"Ours: {nsteps(o)} steps, {ot}", ha="center", va="top", fontsize=6, color=BLUE)
h = [Line2D([], [], color=AVN, lw=1.1, alpha=0.7, label="AV-Nav"),
     Line2D([], [], color=BLUE, lw=1.6, label="Ours"),
     Line2D([], [], ls="", marker="o", mfc="white", mec=INK, ms=4, label="start"),
     Line2D([], [], ls="", marker="*", mfc=ORANGE, mec="none", ms=7, label="sound source")]
fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.0), handlelength=1.8, columnspacing=2.0)
fig.savefig(OUT, facecolor="white")
so = [o["success"] for _, o, _ in eps]; sa = [a["success"] for _, _, a in eps]
print(len(eps), "ours succ", sum(so), "avnav succ", sum(sa), "SPL ours %.3f avnav %.3f" % (np.mean([o["spl"] for _, o, _ in eps]), np.mean([a["spl"] for _, _, a in eps])))
