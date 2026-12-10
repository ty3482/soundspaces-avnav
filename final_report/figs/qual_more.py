"""Appendix gallery: the 7 remaining traced test episodes (same drawing code as qual.py)."""
import pickle
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import FancyBboxPatch, Arc, Rectangle
from matplotlib.lines import Line2D
from scipy import ndimage

FD = "/gpfs/share/apps/latex/2019/texmf-dist/fonts/opentype/public/tex-gyre/texgyreheros-{}.otf"
for v in ("regular", "bold", "italic", "bolditalic"):
    font_manager.fontManager.addfont(FD.format(v))
plt.rcParams.update({"font.family": "TeX Gyre Heros", "font.size": 7, "pdf.fonttype": 42})
BLUE, ORANGE, GREY, RED, GREEN, INK, FLOOR, HAIR = "#2f6fb5", "#d9822b", "#8d867a", "#c0392b", "#3d8b5f", "#1f1d1a", "#ece8df", "#cfc8bb"
ROLL = Path("/gpfs/scratch/th3482/projects/soundspaces_avnav/runs/demo-trace-v1/rollouts/ours")
OUT = Path(__file__).resolve().parents[1] / "figures" / "fig_qual_more.pdf"
EPS = [(k, None) for k in ["frl_apartment_4-8447", "frl_apartment_4-10867", "apartment_1-9272", "apartment_1-9365", "apartment_1-23350", "apartment_1-26637", "apartment_1-30532"]]
FH = 8.6
bcmap = LinearSegmentedColormap.from_list("b", [(*to_rgb(BLUE), 0.0), (*to_rgb(BLUE), 0.85)])


def load(key):
    d = pickle.load(open(ROLL / f"{key}.pkl", "rb"))
    st = [s for s in d["steps"] if "internals" in s]
    g = (float(d["goal"][0]), float(d["goal"][2]))
    xs = np.array([s["internals"]["pose"]["x"] for s in st]); zs = np.array([s["internals"]["pose"]["z"] for s in st])
    est = np.array([s["internals"]["estimate"] for s in st], float)
    err = np.hypot(est[:, 0] - g[0], est[:, 1] - g[1])
    return d, st, g, xs, zs, est, err


def picks(xs, zs, g, err, key):
    n = len(xs)
    if key.endswith("22097"):
        # wrong peak (t=1), recovery (first err<1.5), arrival at source, final stop
        rec = int(np.argmax(err[2:] < 1.5)) + 2
        arr = int(np.argmax(np.hypot(xs - g[0], zs - g[1]) < 0.1))
        return [1, rec, arr, n - 1]
    return [1, int(0.25 * n), int(0.6 * n), n - 1]


def floor(ax, graph, ext):
    res = 0.1
    x0, x1, z0, z1 = ext
    W, H = int((x1 - x0) / res) + 1, int((z1 - z0) / res) + 1
    m = np.zeros((H, W))
    ii = ((graph[:, 2] - z0) / res).astype(int); jj = ((graph[:, 0] - x0) / res).astype(int)
    ok = (ii >= 0) & (ii < H) & (jj >= 0) & (jj < W)
    m[ii[ok], jj[ok]] = 1
    m = ndimage.binary_dilation(m, np.ones((5, 5))).astype(float)
    m = ndimage.gaussian_filter(m, 1.2)
    X = x0 + np.arange(W) * res; Z = z0 + np.arange(H) * res
    ax.contourf(X, Z, m, levels=[0.5, 2], colors=[FLOOR], zorder=0)
    ax.contour(X, Z, m, levels=[0.5], colors=["#b8b0a2"], linewidths=0.4, zorder=1.5)


def sound(ax, x, z, r):
    ax.scatter([x], [z], s=22, c=ORANGE, edgecolors="white", linewidths=0.6, zorder=9)
    for k, rr in enumerate((r, 1.7 * r)):
        ax.add_patch(Arc((x, z), 2 * rr, 2 * rr, theta1=-50, theta2=50, color=ORANGE, lw=0.8, alpha=1 - 0.35 * k, zorder=9))


def panel(ax, d, st, g, xs, zs, err, k, ext, scale):
    it = st[k]["internals"]; pose = it["pose"]
    ox, oz = pose["origin"]; cell = pose["cell"]
    graph = np.asarray(d["graph"])
    floor(ax, graph, ext)
    b = np.asarray(it["belief"], np.float32); p = np.exp(b)
    half = b.shape[0] // 2
    bext = (ox - (half + 0.5) * cell, ox + (half + 0.5) * cell, oz - (half + 0.5) * cell, oz + (half + 0.5) * cell)
    ax.imshow(np.clip(p.T, 0, 1) ** 0.5, extent=bext, cmap=bcmap, vmin=0, vmax=1, origin="lower", interpolation="bilinear", zorder=1)
    ob = np.asarray(it["obstacle"], float).reshape(-1, 2)
    if len(ob):
        ax.scatter(ox + ob[:, 0] * cell, oz + ob[:, 1] * cell, s=1.6 * scale, marker="s", c=RED, alpha=0.75, linewidths=0, zorder=2)
    if it["path"]:
        pa = np.asarray(it["path"], float)
        ax.plot(ox + pa[:, 0] * cell, oz + pa[:, 1] * cell, color=INK, lw=0.7, ls=(0, (2.2, 1.6)), zorder=3)
    ax.plot(xs[: k + 1], zs[: k + 1], color=BLUE, lw=1.5, solid_capstyle="round", solid_joinstyle="round", zorder=4)
    ax.scatter([xs[0]], [zs[0]], marker="s", facecolors="white", edgecolors=INK, s=14, linewidths=0.7, zorder=6)
    sound(ax, g[0], g[1], 0.35)
    ex, ez = it["estimate"]
    ax.scatter([ex], [ez], marker="x", c=INK, s=22, linewidths=1.1, zorder=10)
    h = np.deg2rad(pose["heading"]); c, s_ = np.cos(h), np.sin(h); L = 0.55
    tri = np.array([[xs[k] + L * c, zs[k] + L * s_], [xs[k] - 0.3 * c - 0.28 * s_, zs[k] - 0.3 * s_ + 0.28 * c], [xs[k] - 0.3 * c + 0.28 * s_, zs[k] - 0.3 * s_ - 0.28 * c]])
    ax.add_patch(plt.Polygon(tri, closed=True, fc=BLUE, ec="white", lw=0.6, zorder=11))
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[3], ext[2]); ax.set_aspect("equal"); ax.axis("off")
    # RGB inset in emptiest corner
    pts = np.c_[graph[:, 0], graph[:, 2]]
    pts = np.r_[pts, np.c_[ox + ob[:, 0] * cell, oz + ob[:, 1] * cell]] if len(ob) else pts
    w = 0.27
    best = None
    for cx, cz in [(0, 0), (1, 0), (0, 1), (1, 1)]:
        fx0 = ext[0] + cx * (1 - w) * (ext[1] - ext[0]); fx1 = fx0 + w * (ext[1] - ext[0])
        hgt = w * (ext[1] - ext[0])
        fz0 = ext[2] + cz * (ext[3] - ext[2] - hgt); fz1 = fz0 + hgt
        traj = np.r_[np.c_[xs, zs], [[g[0], g[1]], [ex, ez]]]
        hard = np.sum((traj[:, 0] > fx0 - .8) & (traj[:, 0] < fx1 + .8) & (traj[:, 1] > fz0 - .8) & (traj[:, 1] < fz1 + .8))
        soft = np.sum((pts[:, 0] > fx0) & (pts[:, 0] < fx1) & (pts[:, 1] > fz0) & (pts[:, 1] < fz1))
        sc = hard * 100 + soft
        if best is None or sc < best[0]:
            best = (sc, cx, cz)
    _, cx, cz = best
    pad = 0.02
    ia = ax.inset_axes([pad + cx * (1 - w - 2 * pad), (1 - cz) * (1 - w * (ext[1] - ext[0]) / (ext[3] - ext[2]) - 2 * pad) + pad, w, w * (ext[1] - ext[0]) / (ext[3] - ext[2])])
    kk = k
    while kk > 0 and np.asarray(st[kk]["rgb"]).mean() < 40:
        kk -= 1
    im = ia.imshow(st[kk]["rgb"], interpolation="bilinear"); ia.set_xticks([]); ia.set_yticks([])
    for sp in ia.spines.values():
        sp.set_visible(False)
    ia.patch.set_alpha(0)
    rb = FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.09", transform=ia.transAxes,
                        fc="none", ec=INK, lw=0.5, zorder=5)
    ia.add_patch(rb); im.set_clip_path(rb)
    ax.text(0.0, 1.015, f"t = {k}", transform=ax.transAxes, ha="left", va="bottom", fontsize=6.5, fontweight="bold", color=INK)
    e = err[k]
    ax.text(1.0, 1.015, f"loc. error {e:.1f} m", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.3,
            color=GREEN if e < 1.0 else (RED if e > 3 else GREY))
    return (cx, cz)


def main():
    fig = plt.figure(figsize=(6.875, FH))
    L, R, B, T = 0.045, 0.997, 0.032, 0.99
    rh = (T - B) / len(EPS); gap = 0.006
    info = []
    for r, (key, _) in enumerate(EPS):
        d, st, g, xs, zs, est, err = load(key)
        graph = np.asarray(d["graph"])
        allx = np.r_[graph[:, 0], xs, est[:, 0]]; allz = np.r_[graph[:, 2], zs, est[:, 1]]
        ext = [allx.min() - 0.6, allx.max() + 0.6, allz.min() - 0.6, allz.max() + 0.6]
        pw = (R - L - 3 * gap) / 4
        ph = rh - 0.16 / FH
        # fit aspect: panel box in inches
        bw, bh = pw * 6.875, ph * FH
        ar = (ext[3] - ext[2]) / (ext[1] - ext[0])
        if ar < bh / bw:
            extra = (bh / bw * (ext[1] - ext[0]) - (ext[3] - ext[2])) / 2; ext[2] -= extra; ext[3] += extra
        else:
            extra = ((ext[3] - ext[2]) * bw / bh - (ext[1] - ext[0])) / 2; ext[0] -= extra; ext[1] += extra
        scale = bw / (ext[1] - ext[0]) * 72 * 0.5 / 4
        ks = picks(xs, zs, g, err, key)
        y0 = T - (r + 1) * rh
        for c, k in enumerate(ks):
            ax = fig.add_axes([L + c * (pw + gap), y0 + 0.004, pw, ph])
            corner = panel(ax, d, st, g, xs, zs, err, k, ext, scale)
            if c == 0:
                corner0 = corner
        # scale bar on first panel bottom-right
        ax0 = fig.axes[-4]
        traj = np.c_[np.r_[xs, g[0], est[:, 0]], np.r_[zs, g[1], est[:, 1]]]
        for cc in [(1, 0), (0, 0), (1, 1), (0, 1)]:
            if cc == corner0:
                continue
            sx = ext[0] + 0.4 if cc[0] == 0 else ext[1] - 2.4
            sz = ext[2] + 1.5 if cc[1] == 0 else ext[3] - 0.35
            if not np.any((traj[:, 0] > sx - .4) & (traj[:, 0] < sx + 2.4) & (abs(traj[:, 1] - sz) < 0.8)):
                break
        ax0.plot([sx, sx + 2], [sz, sz], color=INK, lw=1.2, solid_capstyle="butt", zorder=12)
        ax0.text(sx + 1, sz - 0.12, "2 m", ha="center", va="bottom", fontsize=5.8, color=INK, zorder=12)
        scene = key.split("-")[0]
        snd = d["sound"].split("_")[0] if d["sound"].split("_")[-1].isdigit() or d["sound"].endswith("short_2") else d["sound"]
        fig.text(0.012, y0 + ph / 2, f"{scene}", rotation=90, ha="center", va="center", fontsize=6.8, fontweight="bold", color=INK)
        dist = np.hypot(xs - g[0], zs - g[1])
        late = key.endswith("22097") and dist[17] < 0.25 and dist[-1] < 0.25
        tag = "late STOP · " if late else ""
        if late:
            axs = fig.axes[-4:]
            for a, txt in ((axs[2], "at the source, no STOP yet"), (axs[3], "STOP at t = %d" % (len(st) - 1))):
                a.text(0.5, 0.97, txt, transform=a.transAxes, ha="center", va="top", fontsize=6.2, fontstyle="italic", color=INK, zorder=13,
                       bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.8))
        fig.text(0.029, y0 + ph / 2, f"{d['sound']} · SPL {d['spl']:.2f} · {len(st)} steps", rotation=90, ha="center", va="center", fontsize=5.0, color=GREY)
        info.append((key, ks, round(d["spl"], 2), len(st), [round(float(err[k]), 1) for k in ks]))
    h = [Line2D([], [], color=BLUE, lw=1.5, label="walked path"),
         Line2D([], [], color=INK, lw=0.7, ls=(0, (2.2, 1.6)), label="planned path"),
         Line2D([], [], marker="s", ls="", mfc=(*to_rgb(BLUE), 0.5), mec="none", ms=6, label="source belief"),
         Line2D([], [], marker="x", ls="", color=INK, ms=4.5, mew=1.1, label="belief estimate"),
         Line2D([], [], marker="o", ls="", mfc=ORANGE, mec="white", ms=5, label="true source"),
         Line2D([], [], marker="s", ls="", mfc="white", mec=INK, ms=4, label="start"),
         Line2D([], [], marker=">", ls="", mfc=BLUE, mec="white", ms=5.5, label="agent"),
         Line2D([], [], marker="s", ls="", mfc=RED, alpha=0.75, mec="none", ms=3.5, label="seen obstacle"),
         Line2D([], [], marker="s", ls="", mfc=FLOOR, mec=HAIR, ms=6, label="navigable floor")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.52, 0.0), ncol=9, frameon=False, fontsize=6.3,
               handlelength=1.6, columnspacing=1.1, handletextpad=0.4)
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=300)
    for i in info:
        print(i)


if __name__ == "__main__":
    main()
