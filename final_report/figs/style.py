"""Shared look of all report figures: font, palette and the map-drawing helpers."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Arc, FancyBboxPatch, Polygon
from scipy import ndimage

FONT_DIR = "/gpfs/share/apps/latex/2019/texmf-dist/fonts/opentype/public/tex-gyre/"
for _v in ("regular", "bold", "italic", "bolditalic"):
    font_manager.fontManager.addfont(FONT_DIR + f"texgyreheros-{_v}.otf")
plt.rcParams.update({
    "font.family": "TeX Gyre Heros", "font.size": 7, "pdf.fonttype": 42,
    "mathtext.fontset": "custom", "mathtext.rm": "TeX Gyre Heros",
    "mathtext.it": "TeX Gyre Heros:italic", "mathtext.bf": "TeX Gyre Heros:bold",
    "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.2, "ytick.major.size": 2.2, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.labelpad": 2.5,
    "xtick.major.pad": 2, "ytick.major.pad": 2,
})

BLUE, BLUE_F, BLUE_L = "#2f6fb5", "#e6eef8", "#9dbbe0"
GREEN, GREEN_F = "#3d8b5f", "#e4f1e9"
ORANGE, ORANGE_F = "#d9822b", "#fbefdf"
RED, GREY, DGREY, INK = "#c0392b", "#8d867a", "#6b665e", "#1f1d1a"
FLOOR, FLOOR_EDGE, HAIR = "#eeeae1", "#bdb5a6", "#d5cfc3"
BELIEF = LinearSegmentedColormap.from_list("belief", [(*to_rgb(BLUE), 0.0), (*to_rgb(BLUE), 0.9)])


def floor(ax, pts, res=0.08, grid=0.5, zorder=0, fc=FLOOR, ec=FLOOR_EDGE, lw=0.45):
    """Draw the navigable area as one soft shape. pts: (N, 2) node positions in plot coordinates."""
    pts = np.asarray(pts, float)
    x0, z0 = pts.min(0) - 1.0
    x1, z1 = pts.max(0) + 1.0
    w, h = int((x1 - x0) / res) + 1, int((z1 - z0) / res) + 1
    m = np.zeros((h, w))
    m[((pts[:, 1] - z0) / res).round().astype(int), ((pts[:, 0] - x0) / res).round().astype(int)] = 1
    k = int(round(grid / res / 2)) * 2 + 1
    m = ndimage.binary_dilation(m, np.ones((k, k))).astype(float)
    m = ndimage.gaussian_filter(m, 0.1 / res)
    xs, zs = x0 + np.arange(w) * res, z0 + np.arange(h) * res
    ax.contourf(xs, zs, m, levels=[0.5, 2], colors=[fc], zorder=zorder)
    ax.contour(xs, zs, m, levels=[0.5], colors=[ec], linewidths=lw, zorder=zorder + 0.4)


def source(ax, x, z, r=0.36, size=20, zorder=9, arcs=2, both=False):
    """Sound source: orange disc with sound arcs."""
    for k in range(arcs):
        rr = r * (1 + 0.7 * k)
        for th in ((0, 180) if both else (0,)):
            ax.add_patch(Arc((x, z), 2 * rr, 2 * rr, theta1=th - 48, theta2=th + 48, color=ORANGE,
                             lw=0.8, alpha=1 - 0.3 * k, zorder=zorder))
    ax.scatter([x], [z], s=size, c=ORANGE, edgecolors="white", linewidths=0.6, zorder=zorder + 0.1)


def start(ax, x, z, size=15, zorder=7):
    ax.scatter([x], [z], marker="s", s=size, facecolors="white", edgecolors=INK, linewidths=0.75, zorder=zorder)


def agent(ax, x, z, fx, fz, length=0.6, zorder=11):
    """Agent as an arrowhead at (x, z) facing the unit vector (fx, fz), in plot coordinates."""
    px, pz = -fz, fx
    tri = np.array([[x + length * fx, z + length * fz],
                    [x - 0.5 * length * fx + 0.48 * length * px, z - 0.5 * length * fz + 0.48 * length * pz],
                    [x - 0.5 * length * fx - 0.48 * length * px, z - 0.5 * length * fz - 0.48 * length * pz]])
    ax.add_patch(Polygon(tri, closed=True, fc=BLUE, ec="white", lw=0.6, zorder=zorder, joinstyle="round"))


def estimate(ax, x, z, size=22, zorder=10):
    ax.scatter([x], [z], marker="x", c=INK, s=size, linewidths=1.1, zorder=zorder)


def rounded_image(ax, img, radius=0.07, ec=INK, lw=0.5, **kw):
    """Show img in ax with rounded corners and a hairline frame."""
    im = ax.imshow(img, interpolation="bilinear", **kw)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.patch.set_alpha(0)
    box = FancyBboxPatch((0, 0), 1, 1, boxstyle=f"round,pad=0,rounding_size={radius}", transform=ax.transAxes,
                         fc="none", ec=ec, lw=lw, zorder=5, clip_on=False)
    ax.add_patch(box)
    im.set_clip_path(box)
    return im


def scale_bar(ax, x, z, length=2.0, label="2 m", above=True, size=6):
    ax.plot([x, x + length], [z, z], color=INK, lw=1.1, solid_capstyle="butt", zorder=12)
    ax.text(x + length / 2, z, label, ha="center", va="bottom" if above else "top", fontsize=size, color=INK,
            zorder=12, linespacing=1.0, bbox=dict(fc="none", ec="none", pad=1.2))


def clean_axes(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK)
    if grid:
        ax.grid(axis=grid, color=HAIR, lw=0.4)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK)


def tag(ax, text, dx=-0.02, dy=1.03):
    ax.text(dx, dy, text, transform=ax.transAxes, fontsize=8, fontweight="bold", ha="right", va="bottom", color=INK)
