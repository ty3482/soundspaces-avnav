"""Page-1 teaser (fig_teaser.pdf).
(a) One Replica never-heard test episode seen from above: retrained AV-Nav baseline vs. our agent.
(b) Test SPL of the best published method vs. ours on the four benchmark columns.
Numbers in (a) are read from the recorded rollouts; numbers in (b) are those of Table 2 of the report."""
import pickle
from pathlib import Path
import numpy as np
import style as S
from style import plt

ROLL = Path("/gpfs/scratch/th3482/projects/soundspaces_avnav/runs/demo-cases-v3/rollouts")
EP = "apartment_1-4903.pkl"
OUT = Path(__file__).resolve().parents[1] / "figures" / "fig_teaser.pdf"
W, H = 3.25, 3.16

ours = pickle.load(open(ROLL / "ours" / EP, "rb"))
base = pickle.load(open(ROLL / "avnav" / EP, "rb"))
fig = plt.figure(figsize=(W, H))


def axes_in(x, y, w, h):
    return fig.add_axes([x / W, y / H, w / W, h / H])


# overlay in inches for text and glyphs
ov = axes_in(0, 0, W, H)
ov.set_xlim(0, W); ov.set_ylim(0, H); ov.axis("off"); ov.set_zorder(5); ov.patch.set_alpha(0)

# ---------------------------------------------------------------- (a) top-down map
graph = np.asarray(ours["graph"])[:, [0, 2]]
x0, x1 = graph[:, 0].min() - 0.45, graph[:, 0].max() + 0.45
z0, z1 = graph[:, 1].min() - 0.45, graph[:, 1].max() + 0.45
MW = 2.12
MH = MW * (z1 - z0) / (x1 - x0)
MY = H - 0.10 - MH
axm = axes_in(0.03, MY, MW, MH)
axm.set_xlim(x0, x1); axm.set_ylim(z1, z0); axm.set_aspect("equal"); axm.axis("off")
S.floor(axm, graph, res=0.05)

pb = np.array([s["position"] for s in base["steps"]])[:, [0, 2]]
po = np.array([s["position"] for s in ours["steps"]])[:, [0, 2]]
# the baseline revisits the same cells many times: draw each traversed edge with a width that grows with its visit count
edges = {}
for a, b in zip(pb[:-1], pb[1:]):
    if np.allclose(a, b):
        continue
    key = tuple(sorted((tuple(np.round(a, 2)), tuple(np.round(b, 2)))))
    edges[key] = edges.get(key, 0) + 1
for (a, b), n in edges.items():
    axm.plot([a[0], b[0]], [a[1], b[1]], color=S.DGREY, lw=0.7 + 0.5 * np.log2(n), alpha=0.8,
             solid_capstyle="round", zorder=3)
axm.plot(po[:, 0], po[:, 1], color="white", lw=3.4, solid_capstyle="round", solid_joinstyle="round", zorder=4)
axm.plot(po[:, 0], po[:, 1], color=S.BLUE, lw=2.0, solid_capstyle="round", solid_joinstyle="round", zorder=5)
gx, gz = float(ours["goal"][0]), float(ours["goal"][2])
S.source(axm, gx, gz, r=0.42, size=30, arcs=3, both=True, zorder=6)
axm.scatter([po[0, 0]], [po[0, 1]], marker="o", s=26, facecolors="white", edgecolors=S.INK, linewidths=1.0, zorder=8)
S.scale_bar(axm, x1 - 2.6, z1 - 0.55, size=6)
axm.annotate("start", (po[0, 0], po[0, 1]), xytext=(-2, 9), textcoords="offset points", fontsize=6, color=S.INK,
             ha="center", va="bottom")
axm.annotate("sound\nsource", (gx, gz), xytext=(17, -13), textcoords="offset points", fontsize=6, color=S.ORANGE,
             ha="left", va="center", linespacing=0.95, fontweight="bold")

# legend column on the right
n_o, n_b = len(ours["steps"]) - 1, len(base["steps"]) - 1
LX = 0.03 + MW + 0.07
y = H - 0.20
ov.plot([LX, LX + 0.17], [y, y], color=S.BLUE, lw=2.0, solid_capstyle="round")
ov.text(LX + 0.23, y, "Ours", fontsize=7.5, fontweight="bold", color=S.BLUE, va="center")
ov.text(LX, y - 0.125, f"{n_o} steps · SPL {ours['spl']:.2f}", fontsize=6.3, color=S.INK, va="center")
y -= 0.33
ov.plot([LX, LX + 0.17], [y, y], color=S.DGREY, lw=1.6, solid_capstyle="round", alpha=0.8)
ov.text(LX + 0.23, y, "AV-Nav", fontsize=7.5, fontweight="bold", color=S.DGREY, va="center")
ov.text(LX, y - 0.125, f"{n_b} steps · " + ("reaches it" if base["success"] else "never stops"), fontsize=6.3, color=S.RED,
        va="center")

# first-person view of our agent
IW = 0.90
k = int(np.argmax([s["rgb"].astype(float).std() for s in ours["steps"]]))
axi = axes_in(LX, MY + 0.02, IW, IW)
S.rounded_image(axi, ours["steps"][k]["rgb"], radius=0.06)
ov.text(LX, MY + 0.02 + IW + 0.035, f"our agent's view, step {k}", fontsize=5.8, color=S.GREY, va="bottom")
ov.text(0.02, H - 0.03, "(a)", fontsize=8, fontweight="bold", va="top", color=S.INK)

# ---------------------------------------------------------------- (b) dumbbell chart
BY, BH = 0.30, MY - 0.30 - 0.33
ov.plot([0.03, W - 0.03], [MY - 0.085, MY - 0.085], color=S.HAIR, lw=0.5)
ov.text(0.02, MY - 0.13, "(b)", fontsize=8, fontweight="bold", va="top", color=S.INK)
axb = axes_in(0.92, BY, W - 0.92 - 0.10, BH)
rows = [("Replica", "unheard", 63.3, "ASGF-Nav", 90.2, 34.7),
        ("MP3D", "unheard", 52.2, "ASGF-Nav", 78.1, 21.9),
        ("MP3D", "heard", 73.7, "ORAN", 77.2, 54.3),
        ("Replica", "heard", 89.2, "TDGP", 88.6, 74.4)]
for i, (ds, task, pub, meth, us, avn) in enumerate(rows):
    axb.axhline(i, color=S.HAIR, lw=0.45, zorder=0)
    axb.plot([avn, avn], [i - 0.13, i + 0.13], color=S.GREY, lw=0.9, zorder=1)
    win = us > pub
    axb.plot([pub, us], [i, i], color=S.BLUE if win else S.GREY, lw=2.2, alpha=0.3, solid_capstyle="butt", zorder=2)
    axb.scatter([pub], [i], s=20, facecolors="white", edgecolors=S.DGREY, linewidths=1.0, zorder=3 if win else 5)
    axb.scatter([us], [i], s=24, facecolors=S.BLUE, edgecolors="white", linewidths=0.5, zorder=4)
    if win:
        axb.text(us + 1.6, i, f"{us:.1f}", ha="left", va="center", fontsize=7, fontweight="bold", color=S.BLUE)
        axb.text(pub - 1.8, i, f"{meth} {pub:.1f}", ha="right", va="center", fontsize=5.8, color=S.DGREY)
        if us - pub > 10:
            axb.text((pub + us) / 2, i - 0.17, f"+{us - pub:.1f}", ha="center", va="bottom", fontsize=6.2, color=S.BLUE,
                     fontweight="bold")
    else:
        axb.text(us - 1.8, i, f"{us:.1f}", ha="right", va="center", fontsize=7, fontweight="bold", color=S.BLUE)
        axb.text(pub + 1.3, i - 0.3, f"{meth} {pub:.1f}  (tie)", ha="right", va="bottom", fontsize=5.8, color=S.DGREY)
    axb.text(-0.035, i, r"$\bf{%s}$ %s" % (ds, task), transform=axb.get_yaxis_transform(), ha="right", va="center",
             fontsize=6.6, color=S.INK)
axb.set_ylim(3.45, -0.55); axb.set_xlim(18, 100)
axb.set_yticks([])
axb.set_xticks([20, 40, 60, 80])
for sp in ("top", "right", "left"):
    axb.spines[sp].set_visible(False)
axb.set_xlabel("Test SPL (%)", fontsize=6.8, labelpad=1.5)
axb.tick_params(axis="x", labelsize=6.2)
# legend above the chart, in inches
ly = BY + BH + 0.09
lx = 0.92
ov.plot([lx, lx], [ly - 0.04, ly + 0.04], color=S.GREY, lw=0.9)
ov.text(lx + 0.05, ly, "AV-Nav paper", fontsize=5.8, color=S.DGREY, va="center")
ov.scatter([lx + 0.74], [ly], s=18, facecolors="white", edgecolors=S.DGREY, linewidths=1.0)
ov.text(lx + 0.81, ly, "best published", fontsize=5.8, color=S.DGREY, va="center")
ov.scatter([lx + 1.56], [ly], s=22, facecolors=S.BLUE, edgecolors="white", linewidths=0.5)
ov.text(lx + 1.63, ly, "Ours", fontsize=6.2, color=S.BLUE, va="center", fontweight="bold")

fig.savefig(OUT, facecolor="white")
print("wrote", OUT, "| ours", n_o, round(ours["spl"], 2), "| baseline", n_b, base["success"], "| view step", k)
