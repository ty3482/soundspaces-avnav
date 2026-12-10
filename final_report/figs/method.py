"""Method overview (fig_method.pdf): one test-time step of the agent, drawn with the real data of one
recorded step (episode and step below). Notation follows Sec. 3 of the report."""
import pickle
from pathlib import Path
import numpy as np
import matplotlib
import style as S
from style import plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

PKL = "/gpfs/scratch/th3482/projects/soundspaces_avnav/runs/demo-trace-v1/rollouts/ours/apartment_1-6808.pkl"
K = 16
OUT = Path(__file__).resolve().parents[1] / "figures" / "fig_method.pdf"
BAND = "#fbfaf7"

d = pickle.load(open(PKL, "rb"))
st = d["steps"][K]
it = st["internals"]
W, H = 6.875, 2.66
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")


def box(x, y, w, h, ec, fc, ls="-", lw=0.7, r=0.05, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", ec=ec, fc=fc, lw=lw, ls=ls,
                                zorder=z))


def txt(x, y, s, size=6.5, c=S.INK, w="normal", ha="center", va="center", style="normal", z=6):
    return ax.text(x, y, s, fontsize=size, color=c, fontweight=w, ha=ha, va=va, style=style, zorder=z)


def arrow(p, q, c=S.INK, ls="-", lw=0.7, cs="arc3", z=4):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>,head_length=3.0,head_width=1.5", color=c, lw=lw, ls=ls,
                                 connectionstyle=cs, shrinkA=0, shrinkB=0, zorder=z, joinstyle="miter"))


def inset(x, y, w, h, frame=True):
    a = fig.add_axes([x / W, y / H, w / W, h / H])
    a.set_xticks([]); a.set_yticks([])
    for sp in a.spines.values():
        sp.set_visible(frame); sp.set_color(S.HAIR); sp.set_linewidth(0.5)
    return a


def badge(x, y, n, c):
    ax.add_patch(Circle((x, y), 0.062, fc=c, ec="none", zorder=7))
    txt(x, y - 0.004, str(n), size=5.8, c="white", w="bold", z=8)


# ------------------------------------------------------------------ bands
R1, R2, R3 = 2.02, 1.40, 0.77          # row centres
BY0, BY1 = 0.30, 2.41
for x0, x1, title, c in [(0.04, 1.21, "Observations", S.ORANGE),
                         (1.29, 4.40, "Learned policy  (PPO + auxiliary goal loss)", S.BLUE),
                         (4.48, 6.42, "Localise-then-plan  (test time, no training)", S.GREEN)]:
    box(x0, BY0, x1 - x0, BY1 - BY0, S.HAIR, BAND, lw=0.5, r=0.07, z=0)
    txt((x0 + x1) / 2, 2.53, title, size=7.5, w="bold", c=c)

# ------------------------------------------------------------------ observations
T = 0.47
a = inset(0.12, R1 - T / 2, T, T, frame=False); S.rounded_image(a, st["rgb"], radius=0.08, ec=S.FLOOR_EDGE)
a = inset(0.66, R1 - T / 2, T, T, frame=False); S.rounded_image(a, it["depth"], radius=0.08, ec=S.FLOOR_EDGE, cmap="gray", vmin=0,
                                                                  vmax=float(np.percentile(it["depth"], 99.5)))
txt(0.625, R1 - T / 2 - 0.075, "RGB-D image, 128 × 128", size=5.8, c=S.GREY)
wv = np.asarray(it["wave"], dtype=float)
a = inset(0.12, R2 - 0.17, 1.01, 0.38, frame=False)
t = np.arange(wv.shape[1]); m = max(np.abs(wv).max(), 1e-6)   # both ears share one scale
for ch, sgn, col in ((0, 1, S.ORANGE), (1, -1, "#e9b47c")):
    a.fill_between(t, 0, sgn * wv[ch] / m, color=col, lw=0)
a.axhline(0, color="white", lw=0.5)
a.set_xlim(0, len(t) - 1); a.set_ylim(-1.08, 1.08)
a.text(0.0, 0.98, "L", transform=a.transAxes, fontsize=5.5, va="top", color=S.DGREY)
a.text(0.0, 0.02, "R", transform=a.transAxes, fontsize=5.5, va="bottom", color=S.DGREY)
txt(0.625, R2 - 0.245, "two-ear audio, 1 s", size=5.8, c=S.GREY)
box(0.12, R3 - 0.15, 1.01, 0.30, S.ORANGE, S.ORANGE_F)
txt(0.625, R3, r"own pose  $p_t = (x, z, \theta)$", size=6.5)

# ------------------------------------------------------------------ fixed features (hand-computed)
EX0, EX1 = 1.38, 2.10
NX0, NX1 = 2.21, 2.75
BH = 0.31
box(EX0, R2 - 0.22, EX1 - EX0, 0.44, S.GREEN, S.GREEN_F)
a = inset(EX0 + 0.05, R2 - 0.16, EX1 - EX0 - 0.10, 0.215)
cu = np.asarray(it["cues"], dtype=float).reshape(5, 24)
cu = (cu - cu.mean(1, keepdims=True)) / (cu.std(1, keepdims=True) + 1e-6)
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("bo", [S.BLUE, "#ffffff", S.ORANGE])
a.imshow(cu, cmap=cmap, vmin=-2.2, vmax=2.2, aspect="auto", interpolation="nearest")
txt((EX0 + EX1) / 2, R2 + 0.14, "binaural cues", size=6.5)
txt((EX0 + EX1) / 2, R2 - 0.285, "5 cues × 24 bands", size=5.8, c=S.GREY)

MS = 0.40
box(EX0, R3 - 0.30, EX1 - EX0, 0.60, S.GREEN, S.GREEN_F)
a = inset((EX0 + EX1) / 2 - MS / 2, R3 - 0.265, MS, MS)
mp = np.asarray(it["map"], dtype=float)
C0, NC = 8, 15                           # central 15 x 15 cells of the 31 x 31 map (agent in the middle)
cr = mp[:, C0:C0 + NC, C0:C0 + NC]
img = np.ones((NC, NC, 3))


def tint(img, alpha, colour):
    alpha = np.clip(alpha, 0, 1)[..., None]
    return img * (1 - alpha) + alpha * np.asarray(matplotlib.colors.to_rgb(colour))


seen = (cr[0] > 1e-3)[..., None]
img = np.where(seen, tint(img, 0.35 + 0.6 * cr[0] / (cr[0].max() + 1e-6), S.BLUE), img)
img = tint(img, cr[1] / (cr[1].max() + 1e-6), S.RED)
a.imshow(img, interpolation="nearest", extent=(-0.5, NC - 0.5, NC - 0.5, -0.5))
for g in np.arange(0.5, NC - 1, 1):
    a.axhline(g, color="#efebe3", lw=0.15); a.axvline(g, color="#efebe3", lw=0.15)
a.plot([15 - C0], [15 - C0], marker="^", ms=2.6, color=S.INK, mec="white", mew=0.3)
txt((EX0 + EX1) / 2, R3 + 0.215, "spatial map", size=6.5)
txt((EX0 + EX1) / 2, R3 - 0.365, "3 × 31 × 31 cells", size=5.8, c=S.GREY)

# ------------------------------------------------------------------ encoders
for y, name in [(R1, "Visual CNN"), (R2, "MLP"), (R3, "Map CNN")]:
    box(NX0, y - BH / 2, NX1 - NX0, BH, S.BLUE, S.BLUE_F)
    txt((NX0 + NX1) / 2, y + 0.055, name, size=6.5)
    txt((NX0 + NX1) / 2, y - 0.075, "512", size=5.6, c=S.GREY)
arrow((1.15, R1), (NX0, R1))
arrow((1.15, R2), (EX0, R2)); arrow((EX1, R2), (NX0, R2))
arrow((1.15, R3), (EX0, R3)); arrow((EX1, R3), (NX0, R3))

# ------------------------------------------------------------------ fusion and GRU
CX = 2.92
ax.add_patch(Circle((CX, R2), 0.075, ec=S.INK, fc="white", lw=0.6, zorder=3))
txt(CX, R2 - 0.004, "c", size=6.5, w="bold")
arrow((NX1, R2), (CX - 0.075, R2))
for y in (R1, R3):
    arrow((NX1, y), (CX, R2 + np.sign(y - R2) * 0.075), cs="angle,angleA=0,angleB=90,rad=4")
GX0, GX1 = 3.11, 3.47
box(GX0, R3 - 0.16, GX1 - GX0, R1 - R3 + 0.32, S.BLUE, S.BLUE_F)
txt((GX0 + GX1) / 2, R2 + 0.09, "GRU", size=7.2, w="bold", c=S.BLUE)
txt((GX0 + GX1) / 2, R2 - 0.06, "2 layers", size=5.6, c=S.GREY)
txt((GX0 + GX1) / 2, R2 - 0.16, "512", size=5.6, c=S.GREY)
arrow((CX + 0.075, R2), (GX0, R2))

# ------------------------------------------------------------------ heads
HX0, HX1 = 3.59, 4.33
HM = (HX0 + HX1) / 2
box(HX0, R1 - 0.23, HX1 - HX0, 0.46, S.BLUE, S.BLUE_F)
txt(HM, R1 + 0.15, "actor", size=6.5)
lg = np.asarray(it["logits"], dtype=float); pr = np.exp(lg - lg.max()); pr /= pr.sum()
a = fig.add_axes([(HX0 + 0.11) / W, (R1 - 0.125) / H, (HX1 - HX0 - 0.22) / W, 0.19 / H])
a.bar(range(4), pr, color=[S.BLUE if i == pr.argmax() else S.BLUE_L for i in range(4)], width=0.72)
a.set_ylim(0, 1); a.set_xlim(-0.6, 3.6); a.axis("off")
for i, l in enumerate("SFLR"):
    txt(HX0 + 0.11 + (i + 0.6) / 4.2 * (HX1 - HX0 - 0.22), R1 - 0.17, l, size=5.4, c=S.DGREY)
box(HX0, R2 - 0.14, HX1 - HX0, 0.28, S.GREY, "white", ls=(0, (3, 2)))
txt(HM, R2, r"critic  $V(s_t)$", size=6.3, c=S.GREY)
box(HX0, R3 - 0.275, HX1 - HX0, 0.55, S.BLUE, S.BLUE_F)
txt(HM, R3 + 0.185, "goal head", size=6.5)
aux = np.asarray(it["aux"], dtype=float)[0]
dist, cb, sb = float(np.expm1(aux[0])), aux[1], aux[2]
cc = (HX0 + 0.165, R3 - 0.065); rr = 0.115
ax.add_patch(Circle(cc, rr, ec=S.FLOOR_EDGE, fc="white", lw=0.5, zorder=3))
nb = float(np.hypot(cb, sb)) + 1e-9
arrow(cc, (cc[0] - rr * 0.92 * sb / nb, cc[1] + rr * 0.92 * cb / nb), c=S.ORANGE, lw=0.9, z=5)
ax.plot([cc[0]], [cc[1]], marker="^", ms=2.4, color=S.INK, zorder=6)
txt(cc[0] + rr + 0.045, R3 + 0.0, r"$\hat d_t$ = %.1f m" % dist, size=5.5, ha="left")
txt(cc[0] + rr + 0.045, R3 - 0.125, r"bearing $\hat b_t$", size=5.5, ha="left")
arrow((GX1, R1), (HX0, R1)); arrow((GX1, R3), (HX0, R3))
arrow((GX1, R2), (HX0, R2), ls=(0, (3, 2)), c=S.GREY)
txt(HX0 + 0.10, BY0 + 0.085, r"label $y_t$ (training only)", size=5.6, c=S.GREY, ha="right")
arrow((HX0 + 0.13, BY0 + 0.085), (HM, R3 - 0.275), c=S.GREY, ls=(0, (3, 2)), cs="angle,angleA=0,angleB=90,rad=3")

# ------------------------------------------------------------------ controller thumbnails
ox, oz = it["pose"]["origin"]; cell = it["pose"]["cell"]
graph = np.asarray(d["graph"])[:, [0, 2]]
gx, gz = float(d["goal"][0]), float(d["goal"][2])
px, pz = it["pose"]["x"], it["pose"]["z"]
ex, ez = it["estimate"]
x0, x1 = graph[:, 0].min() - 0.7, graph[:, 0].max() + 0.7
z0, z1 = graph[:, 1].min() - 0.7, graph[:, 1].max() + 0.7
TW = 0.78; TH = TW * (z1 - z0) / (x1 - x0)
TY = BY0 + 0.09
B0X, P0X = 4.55, 5.59
hd = np.deg2rad(it["pose"]["heading"])
walked = np.array([[s["internals"]["pose"]["x"], s["internals"]["pose"]["z"]] for s in d["steps"][:K + 1]])


def mapax(xpos):
    a = inset(xpos, TY, TW, TH)
    a.set_xlim(x0, x1); a.set_ylim(z1, z0); a.set_aspect("auto")
    a.set_facecolor("white")
    return a


a = mapax(B0X)
S.floor(a, graph, res=0.1, lw=0.3)
b = np.asarray(it["belief"], np.float32); p = np.clip(np.exp(b), 0, 1) ** 0.45; half = b.shape[0] // 2
ext = (ox - (half + 0.5) * cell, ox + (half + 0.5) * cell, oz - (half + 0.5) * cell, oz + (half + 0.5) * cell)
a.imshow(p.T, extent=ext, cmap=S.BELIEF, vmin=0, vmax=1, origin="lower", interpolation="bilinear", zorder=1, aspect="auto")
S.source(a, gx, gz, r=0.5, size=11, arcs=1, zorder=5)
S.estimate(a, ex, ez, size=15)
S.agent(a, px, pz, np.cos(hd), np.sin(hd), length=0.62)
a.set_xlim(x0, x1); a.set_ylim(z1, z0)

a = mapax(P0X)
fr = np.asarray(it["free"], dtype=float).reshape(-1, 2)
ob = np.asarray(it["obstacle"], dtype=float).reshape(-1, 2)
ms = (TW / (x1 - x0) * cell * 72) ** 2 * 0.62
a.scatter(ox + fr[:, 0] * cell, oz + fr[:, 1] * cell, s=ms, marker="s", c=S.FLOOR, linewidths=0)
a.scatter(ox + ob[:, 0] * cell, oz + ob[:, 1] * cell, s=ms, marker="s", c=S.RED, alpha=0.6, linewidths=0)
a.plot(walked[:, 0], walked[:, 1], color=S.BLUE, lw=1.1, solid_capstyle="round", solid_joinstyle="round", zorder=4)
if it["path"] is not None:
    pa = np.asarray(it["path"], dtype=float)
    a.plot(ox + pa[:, 0] * cell, oz + pa[:, 1] * cell, color=S.INK, lw=0.7, ls=(0, (2, 1.4)), zorder=5)
S.estimate(a, ex, ez, size=15)
S.agent(a, px, pz, np.cos(hd), np.sin(hd), length=0.62)
a.set_xlim(x0, x1); a.set_ylim(z1, z0)

TT = TY + TH
badge(B0X + 0.06, TT + 0.185, 1, S.GREEN)
txt(B0X + 0.16, TT + 0.185, r"update belief $B_t$", size=6.3, ha="left")
txt(B0X + TW / 2, TT + 0.07, "from all past steps", size=5.4, c=S.GREY)
badge(P0X + 0.06, TT + 0.185, 3, S.GREEN)
txt(P0X + 0.16, TT + 0.185, "plan the path", size=6.3, ha="left")
txt(P0X + TW / 2, TT + 0.07, "Dijkstra, own depth map", size=5.4, c=S.GREY)
arrow((HX1, R3), (B0X, R3))
arrow((B0X + TW, TY + TH * 0.42), (P0X, TY + TH * 0.42))
badge((B0X + TW + P0X) / 2, TY + TH * 0.42 + 0.23, 2, S.GREEN)
txt((B0X + TW + P0X) / 2, TY + TH * 0.42 + 0.09, r"$\hat c_t$", size=6.5)

# ------------------------------------------------------------------ handover and action
HOX0, HOX1 = 4.93, 6.34
HOM = (HOX0 + HOX1) / 2
box(HOX0, R1 - 0.24, HOX1 - HOX0, 0.48, S.GREEN, S.GREEN_F)
badge(HOX0 + 0.11, R1 + 0.13, 4, S.GREEN)
txt(HOX0 + 0.21, R1 + 0.13, "handover", size=6.5, w="bold", c=S.GREEN, ha="left")
txt(HOM, R1 - 0.005, r"far from $\hat c_t$: planner acts", size=5.9)
txt(HOM, R1 - 0.135, r"within $r$: policy acts and STOPs", size=5.9)
arrow((HX1, R1), (HOX0, R1))
txt((HX1 + HOX0) / 2, R1 + 0.075, "policy action", size=5.4, c=S.GREY)
PAX = P0X + TW - 0.12
arrow((PAX, TT + 0.27), (PAX, R1 - 0.24))
txt(PAX - 0.04, (TT + 0.27 + R1 - 0.24) / 2 + 0.01, "first step of the path", size=5.4, c=S.GREY, ha="right")
arrow((HOX1, R1), (6.50, R1))
box(6.50, R1 - 0.18, 0.34, 0.36, S.ORANGE, S.ORANGE_F)
txt(6.67, R1 + 0.065, "action", size=6.2)
txt(6.67, R1 - 0.075, r"$a_t$", size=7.2)

# ------------------------------------------------------------------ legend, evenly spaced by measured widths
ly = 0.12
rend = fig.canvas.get_renderer()


def tw(lab):
    t_ = ax.text(0, 0, lab, fontsize=6); w_ = t_.get_window_extent(rend).width / fig.dpi; t_.remove(); return w_


def chip(ec, fc, ls="-"):
    return lambda lx: box(lx, ly - 0.05, 0.16, 0.10, ec, fc, ls=ls, r=0.02)


items = [(chip(S.BLUE, S.BLUE_F), 0.16, "learned"),
         (chip(S.GREEN, S.GREEN_F), 0.16, "computed, not learned"),
         (chip(S.ORANGE, S.ORANGE_F), 0.16, "input / output"),
         (chip(S.GREY, "white", (0, (3, 2))), 0.16, "training only"),
         (lambda lx: S.agent(ax, lx + 0.04, ly, 1, 0, length=0.06), 0.10, r"agent $p_t$"),
         (lambda lx: S.estimate(ax, lx + 0.05, ly, size=11), 0.10, r"estimate $\hat c_t$"),
         (lambda lx: ax.scatter([lx + 0.05], [ly], s=12, c=S.ORANGE, edgecolors="white", linewidths=0.4, zorder=6), 0.10,
          "true source"),
         (lambda lx: ax.add_patch(Rectangle((lx + 0.02, ly - 0.03), 0.06, 0.06, fc=S.RED, alpha=0.75, lw=0, zorder=6)), 0.10,
          "seen obstacle")]
widths = [mw + 0.05 + tw(lab) for _, mw, lab in items]
gap = (W - 0.16 - sum(widths)) / (len(items) - 1)
lx = 0.08
for (draw, mw, lab), w_ in zip(items, widths):
    draw(lx); txt(lx + mw + 0.05, ly, lab, size=6, ha="left"); lx += w_ + gap

OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=600)
print("wrote", OUT, "| episode", Path(PKL).stem, "step", K, "| goal head distance", round(dist, 2), "| probs", pr.round(2))
