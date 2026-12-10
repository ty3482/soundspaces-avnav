"""Renderer shared by fig_qual and fig_qual_more: recorded episodes of our agent with its internals.

One row per episode, four time steps per row. Each panel is a top-down map card (belief, own obstacle map,
planned and walked path) with the agent's RGB and depth view beside it.
"""
import pickle
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import to_rgb
import style as S

ROLL = Path("/gpfs/scratch/th3482/projects/soundspaces_avnav/runs/demo-trace-v1/rollouts/ours")
W = 6.875
LAB, GAP, TH, TGAP = 0.36, 0.085, 0.40, 0.045      # label column, panel gap, thumbnail size, map-thumb gap
HEAD, FOOT, RGAP, LEG = 0.15, 0.115, 0.07, 0.24    # header line, note line, gap between rows, legend strip
PW = (W - LAB - 3 * GAP) / 4                       # panel width
MW, MH = PW - TH - TGAP, 2 * TH + 0.05             # map card size
SOUND = {"fan_7": "fan", "canon_short_2": "canon", "person_11": "person", "engine_4": "engine",
         "radio_static": "radio static"}


def load(key):
    d = pickle.load(open(ROLL / f"{key}.pkl", "rb"))
    st = [s for s in d["steps"] if "internals" in s]
    g = np.array([d["goal"][0], d["goal"][2]], float)
    xz = np.array([[s["internals"]["pose"]["x"], s["internals"]["pose"]["z"]] for s in st])
    est = np.array([s["internals"]["estimate"] for s in st], float)
    return d, st, g, xz, est, np.hypot(*(est - g).T)


def turn(p, rot):
    """World (x, z) -> plot (u, v); v is drawn downwards. rot=1 turns the scene by 90 degrees (no mirroring)."""
    p = np.asarray(p, float)
    return np.stack([p[..., 1], -p[..., 0]], -1) if rot else p


def extent(graph_uv, mw=MW, mh=MH):
    """Plot limits: the floor's bounding box plus a margin, grown to the card's aspect ratio."""
    lo, hi = graph_uv.min(0) - 0.75, graph_uv.max(0) + 0.75
    w, h = hi - lo
    if h / w < mh / mw:
        e = (w * mh / mw - h) / 2; lo[1] -= e; hi[1] += e
    else:
        e = (h * mw / mh - w) / 2; lo[0] -= e; hi[0] += e
    return lo, hi


def card(fig, x, y, w, h, H):
    """Axes at (x, y, w, h) inches with a rounded hairline frame; returns the axes and the frame (for clipping)."""
    ax = fig.add_axes([x / W, y / H, w / W, h / H])
    ax.axis("off")
    box = FancyBboxPatch((0, 0), 1, 1, boxstyle=f"round,pad=0,rounding_size={0.05 / w:.4f}", transform=ax.transAxes,
                         fc="white", ec=S.HAIR, lw=0.6, zorder=-1, clip_on=False, mutation_aspect=w / h)
    ax.add_patch(box)
    return ax, box


def draw_map(ax, box, d, st, g, xz, est, k, rot, lo, hi):
    it = st[k]["internals"]; pose = it["pose"]
    o = np.array(pose["origin"], float); cell = pose["cell"]
    pt = 72 * MW / (hi[0] - lo[0])                               # points per metre
    S.floor(ax, turn(np.asarray(d["graph"])[:, [0, 2]], rot), res=0.06)
    b = np.asarray(it["belief"], np.float32); half = b.shape[0] // 2
    p = np.clip(np.exp(b), 0, 1) ** 0.5
    r = (half + 0.5) * cell
    if rot:
        img, ext = p[::-1, :], (o[1] - r, o[1] + r, -o[0] - r, -o[0] + r)
    else:
        img, ext = p.T, (o[0] - r, o[0] + r, o[1] - r, o[1] + r)
    im = ax.imshow(img, extent=ext, cmap=S.BELIEF, vmin=0, vmax=1, origin="lower", interpolation="bilinear", zorder=1)
    im.set_clip_path(box)
    ob = np.asarray(it["obstacle"], float).reshape(-1, 2)
    if len(ob):
        ouv = turn(o + ob * cell, rot)
        ax.scatter(ouv[:, 0], ouv[:, 1], s=(0.36 * cell * pt) ** 2, marker="s", c=S.RED, alpha=0.5, linewidths=0, zorder=2)
    if it["path"]:
        pa = turn(o + np.asarray(it["path"], float) * cell, rot)
        ax.plot(pa[:, 0], pa[:, 1], color=S.INK, lw=0.7, ls=(0, (2.2, 1.6)), zorder=3)
    uv = turn(xz, rot)
    ax.plot(uv[: k + 1, 0], uv[: k + 1, 1], color="white", lw=2.6, solid_capstyle="round", solid_joinstyle="round", zorder=4)
    ax.plot(uv[: k + 1, 0], uv[: k + 1, 1], color=S.BLUE, lw=1.4, solid_capstyle="round", solid_joinstyle="round", zorder=4.1)
    S.start(ax, *uv[0], size=13)
    S.source(ax, *turn(g, rot), r=0.42, size=17)
    e = turn(est[k], rot); m = 0.95
    ec = np.clip(e, lo + m, hi - m)
    if np.any(ec != e):                                          # estimate lies outside the card: mark the direction
        dvec = (e - ec) / np.hypot(*(e - ec))
        ax.annotate("", xy=ec + 0.9 * dvec, xytext=ec + 0.22 * dvec, zorder=10,
                    arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.32", color=S.INK, lw=0.9, shrinkA=0, shrinkB=0))
        S.estimate(ax, *ec, size=17)
    else:
        S.estimate(ax, *e, size=17)
    h = np.deg2rad(pose["heading"]); f = turn(np.array([np.cos(h), np.sin(h)]), rot)
    S.agent(ax, *uv[k], *f, length=0.62)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(hi[1], lo[1]); ax.set_aspect("auto")


def bar_corner(graph_uv, traj_uv, lo, hi):
    """Emptiest corner of the card for the scale bar: returns the bar's left end (u, v)."""
    best = None
    for cu in (0, 1):
        for cv in (1, 0):
            u = lo[0] + 0.55 if cu == 0 else hi[0] - 2.55
            v = hi[1] - 0.6 if cv == 1 else lo[1] + 1.25
            def inside(p, pad):
                return np.sum((p[:, 0] > u - pad) & (p[:, 0] < u + 2 + pad) & (p[:, 1] > v - 0.9 - pad) & (p[:, 1] < v + 0.3 + pad))
            score = 50 * inside(traj_uv, 0.3) + inside(graph_uv, 0.1)
            if best is None or score < best[0]:
                best = (score, u, v)
    return best[1], best[2]


def render(eps, out, notes=None):
    """eps: list of (key, picks, rot, tagline). notes: {(row, col): text} printed under a panel."""
    notes = notes or {}
    rows_with_note = {r for r, _ in notes}
    rowh = [HEAD + MH + (FOOT if r in rows_with_note else 0.0) for r in range(len(eps))]
    H = LEG + sum(rowh) + (len(eps) - 1) * RGAP + 0.03
    data = [load(key) for key, *_ in eps]
    dmax = float(np.percentile(np.concatenate([np.asarray(data[r][1][k]["internals"]["depth"], float).ravel()
                                               for r, e in enumerate(eps) for k in e[1]]), 99.5))
    fig = plt.figure(figsize=(W, H))
    ov = fig.add_axes([0, 0, 1, 1]); ov.set_xlim(0, W); ov.set_ylim(0, H); ov.axis("off"); ov.set_zorder(20); ov.patch.set_alpha(0)
    rend = fig.canvas.get_renderer()
    width = lambda t: t.get_window_extent(rend).width / fig.dpi
    info = []
    for r, (key, ks, rot, tagline) in enumerate(eps):
        d, st, g, xz, est, err = data[r]
        guv = turn(np.asarray(d["graph"])[:, [0, 2]], rot)
        lo, hi = extent(guv)
        top = H - 0.03 - sum(rowh[:r]) - r * RGAP
        ymap = top - HEAD - MH
        yc = ymap + MH / 2
        scene, epi = key.rsplit("-", 1)
        ov.text(0.075, yc, scene, rotation=90, ha="center", va="center",
                fontsize=6.8, fontweight="bold", color=S.INK)
        ov.text(0.175, yc, "sound: " + SOUND.get(d["sound"], d["sound"]), rotation=90, ha="center", va="center", fontsize=6.3, color=S.INK)
        ov.text(0.275, yc, tagline or f"SPL {d['spl']:.2f} · {len(st)} steps", rotation=90, ha="center", va="center",
                fontsize=6.3, color=S.GREY)
        for c, k in enumerate(ks):
            x0 = LAB + c * (PW + GAP)
            ax, box = card(fig, x0, ymap, MW, MH, H)
            draw_map(ax, box, d, st, g, xz, est, k, rot, lo, hi)
            if c == 0:
                traj = np.r_[turn(xz, rot), [turn(g, rot)], np.clip(turn(est, rot), lo + 0.95, hi - 0.95)]
                S.scale_bar(ax, *bar_corner(guv, traj, lo, hi), length=2.0, label="2 m", above=True, size=5.6)
            # the agent's view at this step (skip the rare black frame)
            kk = k
            while kk > 0 and np.asarray(st[kk]["rgb"]).mean() < 40:
                kk -= 1
            xt = x0 + MW + TGAP
            a = fig.add_axes([xt / W, (ymap + MH - TH) / H, TH / W, TH / H]); S.rounded_image(a, st[kk]["rgb"], radius=0.09, ec=S.FLOOR_EDGE)
            dep = np.asarray(st[kk]["internals"]["depth"], float)
            a = fig.add_axes([xt / W, ymap / H, TH / W, TH / H])
            S.rounded_image(a, np.clip(dep / dmax, 0, 1) ** 0.55, radius=0.09, ec=S.FLOOR_EDGE, cmap="gray", vmin=0, vmax=1)
            # header: step, who acts, error of the estimate
            yh = top - HEAD + 0.035
            t = ov.text(x0 + 0.005, yh, f"t = {k}", fontsize=6.8, fontweight="bold", color=S.INK, ha="left", va="baseline")
            plan = bool(st[k]["internals"]["by_planner"])
            col, fc = (S.GREEN, S.GREEN_F) if plan else (S.BLUE, S.BLUE_F)
            xc = x0 + 0.005 + width(t) + 0.06
            tc = ov.text(xc + 0.035, yh, "planner" if plan else "policy", fontsize=5.8, color=col, ha="left", va="baseline")
            ov.add_patch(FancyBboxPatch((xc, yh - 0.027), width(tc) + 0.07, 0.105, boxstyle="round,pad=0,rounding_size=0.03",
                                        fc=fc, ec=col, lw=0.45, zorder=-1))
            tv = ov.text(x0 + PW - 0.003, yh, f"{err[k]:.1f} m", fontsize=6.3, fontweight="bold", color=S.INK, ha="right", va="baseline")
            ov.text(x0 + PW - 0.003 - width(tv) - 0.03, yh, "est. error", fontsize=6.0, color=S.GREY, ha="right", va="baseline")
            if (r, c) in notes:
                ov.text(x0 + 0.005, ymap - 0.028, notes[(r, c)], fontsize=6.1, fontstyle="italic", color=S.INK, ha="left", va="top")
        info.append((key, list(ks), round(d["spl"], 2), len(st), [round(float(err[k]), 1) for k in ks],
                     [int(st[k]["internals"]["by_planner"]) for k in ks]))
    # legend
    hs = [Line2D([], [], color=S.BLUE, lw=1.4, label="walked path"),
          Line2D([], [], color=S.INK, lw=0.7, ls=(0, (2.2, 1.6)), label="planned path"),
          Line2D([], [], marker="s", ls="", mfc=(*to_rgb(S.BLUE), 0.55), mec="none", ms=6, label=r"belief $B_t$"),
          Line2D([], [], marker="x", ls="", color=S.INK, ms=4.2, mew=1.1, label=r"estimate $\hat{c}_t$"),
          Line2D([], [], marker="o", ls="", mfc=S.ORANGE, mec="white", ms=5, label="true source"),
          Line2D([], [], marker="s", ls="", mfc="white", mec=S.INK, ms=3.8, mew=0.75, label="start"),
          Line2D([], [], marker=">", ls="", mfc=S.BLUE, mec="white", ms=5.5, label="agent"),
          Line2D([], [], marker="s", ls="", mfc=S.RED, alpha=0.55, mec="none", ms=3.5, label="seen obstacle"),
          Line2D([], [], marker="s", ls="", mfc=S.FLOOR, mec=S.FLOOR_EDGE, mew=0.5, ms=6, label="floor"),
          Line2D([], [], marker="s", ls="", mfc=S.GREEN_F, mec=S.GREEN, mew=0.5, ms=5, label="planner acts"),
          Line2D([], [], marker="s", ls="", mfc=S.BLUE_F, mec=S.BLUE, mew=0.5, ms=5, label="policy acts")]
    fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, -0.004), ncol=len(hs), frameon=False, fontsize=6.0,
               handlelength=1.3, columnspacing=1.0, handletextpad=0.35, borderpad=0.2)
    Path(out).parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    for i in info:
        print(i)
