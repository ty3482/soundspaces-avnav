"""Method overview figure (fig_method.pdf): one test-time step of the agent with real thumbnails."""
import pickle
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle

FD = "/gpfs/share/apps/latex/2019/texmf-dist/fonts/opentype/public/tex-gyre/"
for s in ["regular", "bold", "italic", "bolditalic"]:
    font_manager.fontManager.addfont(FD + f"texgyreheros-{s}.otf")
plt.rcParams.update({"font.family": "TeX Gyre Heros", "font.size": 7, "pdf.fonttype": 42,
                     "mathtext.fontset": "custom", "mathtext.rm": "TeX Gyre Heros",
                     "mathtext.it": "TeX Gyre Heros:italic", "mathtext.bf": "TeX Gyre Heros:bold"})

PKL = "/gpfs/scratch/th3482/projects/soundspaces_avnav/runs/demo-trace-v1/rollouts/ours/frl_apartment_4-15754.pkl"
OUT = Path(__file__).resolve().parents[1] / "figures" / "fig_method.pdf"
K = 14
BLUE, BLUEF = "#2f6fb5", "#e3edf7"
GREEN, GREENF = "#3d8b5f", "#e2f0e8"
ORANGE, ORANGEF = "#d9822b", "#fbeedd"
GREY, RED, INK, HAIR = "#8d867a", "#c0392b", "#1f1d1a", "#cfc8bb"

d = pickle.load(open(PKL, "rb"))
st = d["steps"][K]
it = st["internals"]
W, H = 6.875, 2.5
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")


def box(x, y, w, h, ec, fc, ls="-", lw=0.7, r=0.05, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                ec=ec, fc=fc, lw=lw, ls=ls, zorder=z))


def txt(x, y, s, size=7, c=INK, w="normal", ha="center", va="center", style="normal", z=6):
    ax.text(x, y, s, fontsize=size, color=c, fontweight=w, ha=ha, va=va, style=style, zorder=z)


def arrow(p, q, c=INK, ls="-", lw=0.7, cs="arc3", z=4):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>,head_length=3.2,head_width=1.6", color=c, lw=lw,
                                 ls=ls, connectionstyle=cs, shrinkA=0, shrinkB=0, zorder=z))


def inset(x, y, w, h):
    a = fig.add_axes([x / W, y / H, w / W, h / H])
    a.set_xticks([]); a.set_yticks([])
    for sp in a.spines.values():
        sp.set_color(HAIR); sp.set_linewidth(0.5)
    return a


# ---------------- bands ----------------
R1, R2, R3 = 1.86, 1.27, 0.62          # row centres
BY0, BY1 = 0.27, 2.26                   # band extent
bands = [(0.04, 1.20, "Observations", ORANGE),
         (1.27, 4.30, "Learned policy (PPO + auxiliary goal loss)", BLUE),
         (4.37, 6.36, "Localise-then-plan controller (test time, no training)", GREEN)]
for x0, x1, t, c in bands:
    box(x0, BY0, x1 - x0, BY1 - BY0, HAIR, "#fbfaf7", lw=0.5, r=0.07, z=0)
    txt((x0 + x1) / 2, 2.37, t, size=7.5, w="bold", c=c)

# ---------------- observations ----------------
S = 0.46
a = inset(0.10, R1 - S / 2 + 0.03, S, S); a.imshow(it_rgb := st["rgb"], interpolation="bilinear")
a = inset(0.66, R1 - S / 2 + 0.03, S, S); a.imshow(it["depth"], cmap="gray", interpolation="bilinear")
txt(0.62, R1 - S / 2 - 0.07, "RGB-D  128×128×4", size=6, c=GREY)
# waveform
wv = np.asarray(it["wave"], dtype=float)
a = inset(0.10, R2 - 0.20, 1.02, 0.36)
t = np.arange(wv.shape[1])
m = max(np.abs(wv).max(), 1e-6)  # joint max over both ears
a.fill_between(t, 0, wv[0] / m, color=ORANGE, lw=0, alpha=0.9)
a.fill_between(t, 0, -wv[1] / m, color="#e7ab6c", lw=0, alpha=0.9)
a.plot(t, wv[0] / m, color=ORANGE, lw=0.3); a.plot(t, -wv[1] / m, color="#e7ab6c", lw=0.3)
a.axhline(0, color="white", lw=0.4)
a.set_xlim(0, len(t) - 1); a.set_ylim(-1.05, 1.05)
for sp in a.spines.values():
    sp.set_visible(False)
a.text(0.01, 0.97, "L", transform=a.transAxes, fontsize=5.5, va="top", color=INK)
a.text(0.01, 0.03, "R", transform=a.transAxes, fontsize=5.5, va="bottom", color=INK)
txt(0.62, R2 - 0.28, "binaural audio  2×1 s", size=6, c=GREY)
# pose
box(0.10, R3 - 0.14, 1.02, 0.28, ORANGE, ORANGEF)
txt(0.61, R3, r"own pose  $(x, z, \theta)$", size=7)

# ---------------- policy: encoders ----------------
EX0, EX1 = 1.36, 2.06        # hand-computed column
NX0, NX1 = 2.16, 2.70        # encoder column
BH = 0.30
# cues strip
box(EX0, R2 - 0.21, EX1 - EX0, 0.42, GREEN, GREENF)
a = inset(EX0 + 0.05, R2 - 0.15, EX1 - EX0 - 0.10, 0.20)
cu = np.asarray(it["cues"], dtype=float).reshape(5, 24)
cu = (cu - cu.mean(1, keepdims=True)) / (cu.std(1, keepdims=True) + 1e-6)
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("bo", [BLUE, "#ffffff", ORANGE])
a.imshow(cu, cmap=cmap, vmin=-2.2, vmax=2.2, aspect="auto", interpolation="nearest")
txt((EX0 + EX1) / 2, R2 + 0.135, "binaural cues", size=6.5)
txt((EX0 + EX1) / 2, R2 - 0.27, "5 cues × 24 bands", size=6, c=GREY)
# map
MS = 0.40
box(EX0, R3 - 0.27, EX1 - EX0, 0.52, GREEN, GREENF)
a = inset(EX0 + 0.04, R3 - 0.23, MS, MS)
mp = np.asarray(it["map"], dtype=float)
r0, c0 = 10, 7                        # central 16x16 crop (agent at cell 15,15)
cr = mp[:, r0:r0 + 16, c0:c0 + 16]
img = np.ones((16, 16, 3))
def tint(img, a_, rgb):
    a_ = np.clip(a_, 0, 1)[..., None]
    return img * (1 - a_) + a_ * np.asarray(matplotlib.colors.to_rgb(rgb))
img = tint(img, 0.35 * np.abs(cr[2]) / (np.abs(cr[2]).max() + 1e-6), ORANGE)
img = tint(img, 0.9 * cr[0] / (cr[0].max() + 1e-6), BLUE)
img = tint(img, cr[1] / (cr[1].max() + 1e-6), RED)
a.imshow(img, interpolation="nearest", extent=(-0.5, 15.5, 15.5, -0.5))
for g in np.arange(0.5, 15, 1):
    a.axhline(g, color="#eeeae2", lw=0.2); a.axvline(g, color="#eeeae2", lw=0.2)
a.plot([15 - c0], [15 - r0], marker="o", ms=2.2, color=INK)
txt(EX0 + 0.04 + MS + 0.125, R3 + 0.08, "ego\nmap", size=6, va="center")
txt(EX0 + 0.04 + MS + 0.125, R3 - 0.13, "3×31\n×31", size=5.5, c=GREY)
# encoders
for y, name in [(R1, "VisualCNN"), (R2, "MLP"), (R3, "MapCNN")]:
    box(NX0, y - BH / 2, NX1 - NX0, BH, BLUE, BLUEF)
    txt((NX0 + NX1) / 2, y + 0.05, name, size=6.5)
    txt((NX0 + NX1) / 2, y - 0.08, "512-d", size=5.5, c=GREY)
# arrows obs -> encoders
arrow((1.14, R1 + 0.03), (NX0, R1 + 0.03 if False else R1))
arrow((1.14, R2), (EX0, R2))
arrow((EX1, R2), (NX0, R2))
arrow((EX1, R3), (NX0, R3))
arrow((1.14, R3), (EX0, R3))
txt(1.60, R1 + 0.09, "visual stream", size=6, c=GREY)

# ---------------- GRU ----------------
CX = 2.86
ax.add_patch(Circle((CX, R2), 0.075, ec=INK, fc="white", lw=0.6, zorder=3))
txt(CX, R2 - 0.003, "C", size=6, w="bold")
for y in (R1, R2, R3):
    arrow((NX1, y), (CX - 0.075, R2) if y == R2 else (CX, R2 + np.sign(y - R2) * 0.075),
          cs="angle,angleA=0,angleB=90,rad=4" if y != R2 else "arc3")

GX0, GX1 = 3.06, 3.42
box(GX0, R3 - 0.15, GX1 - GX0, R1 - R3 + 0.30, BLUE, BLUEF)
txt((GX0 + GX1) / 2, R2 + 0.08, "GRU", size=7, w="bold", c=BLUE)
txt((GX0 + GX1) / 2, R2 - 0.08, "2×512", size=6, c=GREY)
arrow((CX + 0.075, R2), (GX0, R2))

# ---------------- heads ----------------
HX0, HX1 = 3.56, 4.22
HH = 0.44
# actor
box(HX0, R1 - HH / 2, HX1 - HX0, HH, BLUE, BLUEF)
txt((HX0 + HX1) / 2, R1 + HH / 2 - 0.07, "actor", size=6.5)
lg = np.asarray(it["logits"], dtype=float); pr = np.exp(lg - lg.max()); pr /= pr.sum()
a = fig.add_axes([(HX0 + 0.10) / W, (R1 - HH / 2 + 0.10) / H, (HX1 - HX0 - 0.20) / W, 0.17 / H])
a.bar(range(4), pr, color=[BLUE if i == pr.argmax() else "#9dbbe0" for i in range(4)], width=0.7)
a.set_ylim(0, 1); a.axis("off")
for i, l in enumerate("SFLR"):
    a.text(i, -0.08, l, ha="center", va="top", fontsize=5.5, color=INK, transform=a.transData)
# critic (training only)
box(HX0, R2 - 0.14, HX1 - HX0, 0.28, GREY, "white", ls=(0, (3, 2)))
txt((HX0 + HX1) / 2, R2, "critic  V(s)", size=6.5, c=GREY)
# goal head
box(HX0, R3 - 0.27, HX1 - HX0, 0.54, BLUE, BLUEF)
txt((HX0 + HX1) / 2, R3 + 0.19, "goal head", size=6.5)
aux = np.asarray(it["aux"], dtype=float)[0]
dist, cb, sb = np.expm1(aux[0]), aux[1], aux[2]
cc = ((HX0 + HX1) / 2 - 0.10, R3 - 0.07); rr = 0.13
ax.add_patch(Circle(cc, rr, ec=HAIR, fc="white", lw=0.5, zorder=3))
nb = np.hypot(cb, sb) + 1e-9
arrow(cc, (cc[0] + rr * 0.95 * sb / nb, cc[1] + rr * 0.95 * cb / nb), c=ORANGE, lw=0.9, z=5)
ax.plot([cc[0]], [cc[1]], marker="^", ms=2.2, color=BLUE, zorder=6)
txt(cc[0] + rr + 0.13, R3 - 0.02, f"{dist:.1f} m", size=5.5, c=INK)
txt(cc[0] + rr + 0.13, R3 - 0.14, r"dist, $\theta$", size=5.5, c=GREY)
for y in (R1, R2, R3):
    tgt = (HX0, y)
    arrow((GX1, y if y != R2 else R2), tgt, ls="-" if y != R2 else (0, (3, 2)), c=INK if y != R2 else GREY)
# training-only label
txt(3.38, 0.335, "GT label (train only)", size=5.5, c=GREY, ha="right")
arrow((3.40, 0.335), (HX0, 0.42), c=GREY, ls=(0, (3, 2)))

# ---------------- controller ----------------
ox, oz = it["pose"]["origin"]; cell = it["pose"]["cell"]
graph = np.asarray(d["graph"]); gx, gz = float(d["goal"][0]), float(d["goal"][2])
px, pz = it["pose"]["x"], it["pose"]["z"]
pad = 0.8
x0, x1 = graph[:, 0].min() - pad, graph[:, 0].max() + pad
z0, z1 = graph[:, 2].min() - pad, graph[:, 2].max() + pad
side = max(x1 - x0, z1 - z0); xc, zc = (x0 + x1) / 2, (z0 + z1) / 2
x0, x1, z0, z1 = xc - side / 2, xc + side / 2, zc - side / 2, zc + side / 2
T = 0.82
TY = BY0 + 0.20
B0X, P0X = 4.50, 5.44
ex, ez = it["estimate"]


def mapax(xpos):
    a = inset(xpos, TY, T, T)
    a.set_xlim(x0, x1); a.set_ylim(z1, z0); a.set_aspect("equal")
    return a


a = mapax(B0X)
b = np.asarray(it["belief"], dtype=np.float32); p = np.exp(b) ** 0.3; half = b.shape[0] // 2
ext = (ox - (half + 0.5) * cell, ox + (half + 0.5) * cell, oz + (half + 0.5) * cell, oz - (half + 0.5) * cell)
a.imshow(p.T, extent=ext, cmap="Blues", vmin=0, vmax=1.3, origin="upper", interpolation="bilinear")
a.scatter(graph[:, 0], graph[:, 2], s=0.4, c="#b9b3a7", linewidths=0)
a.scatter([ex], [ez], marker="x", c=INK, s=14, linewidths=0.9, zorder=6)
a.scatter([gx], [gz], marker="*", c=ORANGE, s=28, edgecolors="white", linewidths=0.4, zorder=5)
a.plot([px], [pz], marker="o", ms=2.6, color=BLUE, zorder=6)
a.set_xlim(x0, x1); a.set_ylim(z1, z0)
txt(B0X + T / 2, TY + T + 0.175, "belief grid", size=6.5)
txt(B0X + T / 2, TY + T + 0.065, "Bayes filter, decay 0.85", size=5.5, c=GREY)

a = mapax(P0X)
fr = np.asarray(it["free"], dtype=float).reshape(-1, 2)
ob = np.asarray(it["obstacle"], dtype=float).reshape(-1, 2)
a.scatter(ox + fr[:, 0] * cell, oz + fr[:, 1] * cell, s=5, marker="s", c="#e9e5dc", linewidths=0)
a.scatter(ox + ob[:, 0] * cell, oz + ob[:, 1] * cell, s=5, marker="s", c=RED, alpha=0.7, linewidths=0)
if it["path"] is not None:
    pa = np.asarray(it["path"], dtype=float)
    a.plot(ox + pa[:, 0] * cell, oz + pa[:, 1] * cell, color=INK, lw=0.7, ls=(0, (2, 1.4)))
a.scatter([ex], [ez], marker="x", c=INK, s=14, linewidths=0.9, zorder=6)
a.plot([px], [pz], marker="o", ms=2.6, color=BLUE, zorder=6)
a.set_xlim(x0, x1); a.set_ylim(z1, z0)
txt(P0X + T / 2, TY + T + 0.175, "Dijkstra planner", size=6.5)
box(P0X + 0.12, TY + T + 0.025, T - 0.24, 0.085, GREY, "white", lw=0.4, r=0.03)
txt(P0X + T / 2, TY + T + 0.066, "depth → occupancy", size=5.2, c=GREY)

# goal head -> belief
arrow((HX1, R3), (B0X, R3 if TY < R3 < TY + T else TY + T / 2))
arrow((B0X + T, TY + T / 2), (P0X, TY + T / 2))
txt((B0X + T + P0X) / 2, TY + T / 2 + 0.09, r"$\hat{g}$", size=7)

# handover
HOX0, HOX1 = 4.90, 6.26
box(HOX0, R1 - 0.22, HOX1 - HOX0, 0.44, GREEN, GREENF)
txt((HOX0 + HOX1) / 2, R1 + 0.12, "handover", size=6.5, w="bold", c=GREEN)
txt((HOX0 + HOX1) / 2, R1 - 0.005, r"$\Vert\hat{g} - p\Vert > r$ ?  planner : policy", size=6)
txt((HOX0 + HOX1) / 2, R1 - 0.13, r"$r$ = 0.5 m Replica, 3 m MP3D", size=5.5, c=GREY)
arrow((HX1, R1), (HOX0, R1))
txt((HX1 + HOX0) / 2 + 0.05, R1 + 0.08, "policy action", size=5.5, c=GREY)
arrow((P0X + T / 2, TY + T + 0.25), (P0X + T / 2, R1 - 0.22))
txt(P0X + T / 2 + 0.05, (TY + T + 0.25 + R1 - 0.22) / 2, "plan action", size=5.5, c=GREY, ha="left")

# output action
arrow((HOX1, R1), (6.50, R1))
box(6.50, R1 - 0.17, 0.33, 0.34, ORANGE, ORANGEF)
txt(6.665, R1 + 0.06, "action", size=6)
txt(6.665, R1 - 0.07, r"$a_t$", size=7)

# ---------------- legend (evenly spaced by measured widths) ----------------
ly = 0.10
rend = fig.canvas.get_renderer()
def tw(lab):
    t_ = ax.text(0, 0, lab, fontsize=6); w_ = t_.get_window_extent(rend).width / fig.dpi; t_.remove(); return w_
chip = lambda lx, ec, fc, ls: box(lx, ly - 0.05, 0.16, 0.10, ec, fc, ls=ls, r=0.02)
def star(lx): ax.scatter([lx + 0.05], [ly], marker="*", c=ORANGE, s=24, edgecolors="white", linewidths=0.3, zorder=6)
def cross(lx): ax.scatter([lx + 0.05], [ly], marker="x", c=INK, s=10, linewidths=0.8, zorder=6)
def dot(lx): ax.plot([lx + 0.05], [ly], marker="o", ms=2.6, color=BLUE, zorder=6)
def sq(lx): ax.add_patch(Rectangle((lx + 0.02, ly - 0.03), 0.06, 0.06, fc=RED, alpha=0.7, lw=0, zorder=6))
items = [(lambda lx: chip(lx, BLUE, BLUEF, "-"), 0.16, "learned"),
         (lambda lx: chip(lx, GREEN, GREENF, "-"), 0.16, "hand-computed / classical"),
         (lambda lx: chip(lx, ORANGE, ORANGEF, "-"), 0.16, "input / output"),
         (lambda lx: chip(lx, GREY, "white", (0, (3, 2))), 0.16, "training-only signal"),
         (star, 0.10, "true source"), (cross, 0.10, r"estimate $\hat{g}$"),
         (dot, 0.10, r"agent $p$"), (sq, 0.10, "obstacle")]
widths = [mw + 0.05 + tw(lab) for _, mw, lab in items]
gap = (6.80 - 0.06 - sum(widths)) / (len(items) - 1)
lx = 0.06
for (draw, mw, lab), w_ in zip(items, widths):
    draw(lx); txt(lx + mw + 0.05, ly, lab, size=6, ha="left"); lx += w_ + gap

OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=600)
print("wrote", OUT, "step", K, "aux dist", round(float(dist), 2))
