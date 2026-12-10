"""Page-1 teaser: (a) same episode, AV-Nav vs ours, top-down; (b) SPL dumbbell vs best published."""
import pickle, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, Arc, Rectangle
from matplotlib.offsetbox import OffsetImage, AnnotationBbox

FD = "/gpfs/share/apps/latex/2019/texmf-dist/fonts/opentype/public/tex-gyre/"
for s in ["regular", "bold", "italic", "bolditalic"]:
    fm.fontManager.addfont(FD + f"texgyreheros-{s}.otf")
plt.rcParams.update({"font.family": "TeX Gyre Heros", "font.size": 7, "pdf.fonttype": 42,
                     "axes.linewidth": 0.5, "xtick.major.width": 0.5, "xtick.major.size": 2})
BLUE, ORANGE, GREY, RED, GREEN, INK, FLOOR, HAIR = ("#2f6fb5", "#d9822b", "#8d867a", "#c0392b",
                                                    "#3d8b5f", "#1f1d1a", "#ece8df", "#cfc8bb")
R = "/gpfs/scratch/th3482/projects/soundspaces_avnav/runs/demo-cases-v3/rollouts/"
EP = "apartment_1-4903.pkl"
OUT = "/gpfs/home/th3482/projects/soundspaces_avnav/final_report/figures/fig_teaser.pdf"
ours = pickle.load(open(R + "ours/" + EP, "rb"))
avn = pickle.load(open(R + "avnav/" + EP, "rb"))

def path(ep):
    p = np.array([s["position"] for s in ep["steps"]])
    return p[:, 0], p[:, 2]

fig = plt.figure(figsize=(3.25, 3.0))
# ---------------- (a) top-down map ----------------
axA = fig.add_axes([0.0, 0.40, 1.0, 0.60])
axA.set_aspect("equal"); axA.axis("off")
g = ours["graph"]; gx, gz = g[:, 0], g[:, 2]
h = 0.5
for x, z in zip(gx, gz):  # outline layer then floor layer -> merged soft shape with a hairline rim
    axA.add_patch(FancyBboxPatch((x - h / 2 - 0.06, z - h / 2 - 0.06), h + 0.12, h + 0.12,
                                 boxstyle="round,pad=0,rounding_size=0.18", fc=HAIR, ec="none", zorder=1))
for x, z in zip(gx, gz):
    axA.add_patch(Rectangle((x - h / 2 - 0.01, z - h / 2 - 0.01), h + 0.02, h + 0.02, fc=FLOOR, ec="none", zorder=2))
ax_, az_ = path(avn)
jit = np.random.default_rng(0).normal(0, 0.05, (len(ax_), 2))  # tiny jitter so overlapping revisits read as density
axA.plot(ax_ + jit[:, 0], az_ + jit[:, 1], color="#6b665e", lw=1.1, alpha=0.55, solid_capstyle="round",
         solid_joinstyle="round", zorder=3)
ox, oz = path(ours)
axA.plot(ox, oz, color="white", lw=3.0, solid_capstyle="round", solid_joinstyle="round", zorder=4)
axA.plot(ox, oz, color=BLUE, lw=1.8, solid_capstyle="round", solid_joinstyle="round", zorder=5)
sx, sz = ours["start"][0], ours["start"][2]
axA.scatter([sx], [sz], s=22, marker="o", fc="white", ec=INK, lw=0.9, zorder=7)
gxo, gzo = ours["goal"][0], ours["goal"][2]
for r in (0.38, 0.62, 0.86):
    for th in (0, 180):
        axA.add_patch(Arc((gxo, gzo), 2 * r, 2 * r, theta1=th - 40, theta2=th + 40, color=ORANGE,
                          lw=0.8, alpha=1.15 - r, zorder=6))
axA.scatter([gxo], [gzo], s=55, marker="*", fc=ORANGE, ec="white", lw=0.5, zorder=8)

xmin, xmax = gx.min() - 0.5, gx.max() + 0.5
zmin, zmax = gz.min() - 0.5, gz.max() + 0.5
pad_r = 3.4  # room on the right for labels + inset
axA.set_xlim(xmin, xmax + pad_r); axA.set_ylim(zmax + 0.2, zmin - 0.75)  # z down = image convention
# scale bar
bx, bz = xmin + 0.15, zmax - 0.05
axA.plot([bx, bx + 2], [bz, bz], color=INK, lw=1.0, solid_capstyle="butt", zorder=9)
axA.text(bx + 1, bz - 0.12, "2 m", ha="center", va="bottom", fontsize=6, color=INK, zorder=9)

# direct labels in the right margin
n_o = len(ours["steps"]) - 1; n_a = len(avn["steps"]) - 1
lx = xmax + 0.25
axA.text(lx, zmin - 0.6, "Same unheard sound,\nsame start", fontsize=6, color=GREY, va="top", style="italic")
axA.plot([lx, lx + 0.5], [zmin + 0.85] * 2, color=BLUE, lw=1.8, solid_capstyle="round")
axA.text(lx + 0.65, zmin + 0.85, "Ours", fontsize=7, fontweight="bold", color=BLUE, va="center")
axA.text(lx, zmin + 1.2, f"{n_o} steps, SPL {ours['spl']:.2f}", fontsize=6, color=INK, va="top")
axA.plot([lx, lx + 0.5], [zmin + 1.85] * 2, color=GREY, lw=1.2, solid_capstyle="round")
axA.text(lx + 0.65, zmin + 1.85, "AV-Nav", fontsize=7, fontweight="bold", color=GREY, va="center")
axA.text(lx, zmin + 2.2, f"{n_a} steps, fails", fontsize=6, color=RED, va="top")
# legend glyphs
axA.scatter([lx + 0.12], [zmin + 3.2], s=14, fc="white", ec=INK, lw=0.8)
axA.text(lx + 0.4, zmin + 3.2, "start", fontsize=6, va="center", color=INK)
axA.scatter([lx + 1.6], [zmin + 3.2], s=30, marker="*", fc=ORANGE, ec="none")
axA.text(lx + 1.88, zmin + 3.2, "sound", fontsize=6, va="center", color=INK)
# first-person RGB inset at the start
k = int(np.argmax([s["rgb"].astype(float).std() for s in ours["steps"]]))
rgb = ours["steps"][k]["rgb"]
iax = fig.add_axes([0.705, 0.43, 0.27, 0.27 * 3.25 / 3.0])
iax.imshow(rgb); iax.set_xticks([]); iax.set_yticks([])
for s in iax.spines.values():
    s.set_linewidth(0.6); s.set_color(INK)
iax.text(0.04, 0.96, f"agent view, step {k}", transform=iax.transAxes, fontsize=5.5, color="white", va="top")
fig.text(0.012, 0.99, "(a)", fontsize=8, fontweight="bold", va="top")

# ---------------- (b) dumbbell ----------------
axB = fig.add_axes([0.235, 0.09, 0.71, 0.28])
rows = [("Replica unheard", 63.3, "ASGF-Nav", 90.2, 34.7), ("MP3D unheard", 52.2, "ASGF-Nav", 78.1, 21.9),
        ("MP3D heard", 73.7, "ORAN", 77.2, 54.3), ("Replica heard", 89.2, "TDGP", 88.6, 74.4)]
for i, (name, pub, meth, us, avs) in enumerate(rows):
    y = i
    axB.axhline(y, color=HAIR, lw=0.4, zorder=0, ls=(0, (1, 2)))
    axB.plot([avs, avs], [y - 0.17, y + 0.17], color=GREY, lw=0.8, alpha=0.6, zorder=1)
    axB.plot([pub, us], [y, y], color=BLUE if us > pub else GREY, lw=1.6, alpha=0.35, solid_capstyle="butt", zorder=2)
    axB.scatter([pub], [y], s=26, fc="none", ec=GREY, lw=1.0, zorder=5 if us <= pub else 3)
    axB.scatter([us], [y], s=16 if us <= pub else 22, fc=BLUE, ec="white", lw=0.4, zorder=4)
    lo, hi = min(pub, us), max(pub, us)
    if us > pub:
        axB.text(pub - 2.2, y, meth, ha="right", va="center", fontsize=6, color=GREY)
        axB.text(us + 1.2, y, f"{us:.1f}", ha="left", va="center", fontsize=7, fontweight="bold", color=BLUE)
        axB.text((pub + us) / 2, y - 0.2, f"+{us - pub:.1f}", ha="center", va="bottom", fontsize=6, color=BLUE)
    else:
        axB.text(us - 2.0, y, f"{us:.1f}", ha="right", va="center", fontsize=7, fontweight="bold", color=BLUE)
        axB.text(pub + 2.0, y, f"{meth} {pub:.1f}", ha="left", va="center", fontsize=6, color=GREY)
        axB.text((pub + us) / 2, y - 0.24, "tie", ha="center", va="bottom", fontsize=6, color=GREY, style="italic")
axB.set_yticks(range(4)); axB.set_yticklabels([r[0] for r in rows], fontsize=7)
axB.tick_params(axis="y", length=0, pad=3)
axB.set_ylim(3.55, -0.6); axB.set_xlim(18, 101)
axB.set_xticks([20, 40, 60, 80, 100]); axB.tick_params(axis="x", labelsize=6, pad=1.5, colors=INK)
for k in ("top", "right", "left"):
    axB.spines[k].set_visible(False)
axB.spines["bottom"].set_color(INK)
axB.set_xlabel("Test SPL (%)", fontsize=7, labelpad=1)
# legend row
axB.text(18, -0.55, "|", color=GREY, fontsize=7, va="center", alpha=0.7)
axB.text(19.5, -0.55, "AV-Nav", color=GREY, fontsize=6, va="center")
axB.scatter([33], [-0.55], s=16, fc="white", ec=GREY, lw=1.0, clip_on=False); axB.text(34.5, -0.55, "best published", color=GREY, fontsize=6, va="center")
axB.scatter([57], [-0.55], s=16, fc=BLUE, ec="none", clip_on=False); axB.text(58.5, -0.55, "Ours", color=BLUE, fontsize=6, va="center", fontweight="bold")
axB.yaxis.label.set_visible(False)
fig.add_artist(plt.Line2D([0.02, 0.98], [0.405, 0.405], lw=0.5, color=HAIR))
fig.text(0.012, 0.385, "(b)", fontsize=8, fontweight="bold", va="top")
fig.savefig(OUT, facecolor="white")
print("wrote", OUT, "ours", n_o, ours["spl"], "avnav", n_a, avn["success"])
