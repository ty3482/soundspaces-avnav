"""Analysis figure: (a) unheard ablation ladder per seed, (b) MP3D unheard success vs route length,
policy alone vs localise-then-plan (same checkpoints/episodes), (c) belief localisation error vs step.
All numbers are read from per-episode metrics.json; nothing is smoothed or filled in."""
import gzip, json, math, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
from matplotlib import font_manager

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "study"))
import final_table as ft  # noqa: E402

RUNS = ft.RUNS
OUT = REPO / "final_report" / "figures" / "fig_analysis.pdf"
SPLIT_MP3D = "/gpfs/scratch/th3482/projects/soundspaces_avnav/data/replica-v1/datasets/audionav/mp3d/v1/test_multiple_unheard/test_multiple_unheard.json.gz"

FD = "/gpfs/share/apps/latex/2019/texmf-dist/fonts/opentype/public/tex-gyre/"
for s in ("regular", "bold", "italic", "bolditalic"):
    font_manager.fontManager.addfont(FD + f"texgyreheros-{s}.otf")
plt.rcParams.update({"font.family": "TeX Gyre Heros", "font.size": 7, "pdf.fonttype": 42,
                     "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "xtick.major.size": 2, "ytick.major.size": 2, "axes.labelsize": 7,
                     "xtick.labelsize": 6, "ytick.labelsize": 6})
BLUE, GREY, INK, ORANGE, HAIR = "#2f6fb5", "#8d867a", "#1f1d1a", "#d9822b", "#cfc8bb"


def path_of(results, config, seed, split):
    if results == "loc:":
        return Path(RUNS).parent / "diag-loc-v1" / config.format(seed=seed) / f"test{split}" / "metrics.json"
    if results.startswith("run:"):
        return Path(RUNS).parent / results[4:] / f"{config}-{seed}" / "test-sampled-unheard" / "metrics.json"
    return Path(RUNS) / results / f"{config}-{seed}" / "best" / f"test{split}-T1.0proto" / "metrics.json"


def episodes(spec, seed):
    results, split, config, _ = spec
    return json.loads(path_of(results, config, seed, split).read_text())["episodes"]


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=HAIR, lw=0.4, alpha=0.6)
    ax.set_axisbelow(True)


fig = plt.figure(figsize=(6.875, 2.1))
gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.0, 1.0], wspace=0.32, left=0.055, right=0.99, bottom=0.25, top=0.9)
axa, axb, axc = (fig.add_subplot(gs[i]) for i in range(3))
report = {}

# (a) ladder
L = ft.LADDERS["unheard"]
# last step = final controller per dataset (Replica: + wall edges, the README Section 2 entry 90.2; MP3D: localise & plan)
rows = [(r[0], dict(r[1])) for r in L[:6]]
rows[5][1]["Replica"] = L[6][1]["Replica"]
labels = ["AV-Nav\nretrained", "+ binaural\ncues", "+ map &\n2-layer\nGRU", "+ entropy\non val.", "+ goal\nhead", "+ localise\n& plan"]
x = np.arange(len(rows))
for ds, col, pub, off in (("Replica", BLUE, 63.3, -0.07), ("MP3D", GREY, 52.2, 0.07)):
    means = []
    for i, (_, spec) in enumerate(rows):
        res, split, cfg, seeds = spec[ds]
        vals = [100 * json.loads(path_of(res, cfg, s, split).read_text())["summary"]["spl"] for s in seeds.split()
                if path_of(res, cfg, s, split).exists()]
        means.append(np.mean(vals))
        axa.scatter(np.full(len(vals), i + off), vals, s=4, color=col, alpha=0.55, lw=0, zorder=3)
    report[f"a {ds}"] = [round(m, 1) for m in means]
    axa.plot(x + off, means, color=col, lw=1.0, marker="o", ms=3.2, zorder=4)
    axa.axhline(pub, color=col, lw=0.6, ls=(0, (3, 2)), zorder=1)
    axa.text(5.85, pub - 1.0, f"best published ({pub})", color=col, fontsize=5.5, ha="right", va="top")
    axa.text(5.25, means[-1], ds, color=col, fontsize=6.5, ha="left", va="center", fontweight="bold")
axa.set_xticks(x)
axa.set_xticklabels(labels, fontsize=5.5)
axa.set_xlim(-0.3, 5.9)
axa.set_ylim(15, 100)
axa.set_ylabel("Test SPL (%), unheard sounds")
style(axa)

# (b) MP3D unheard: success vs geodesic route length
geo = {}
for e in json.load(gzip.open(SPLIT_MP3D))["episodes"]:
    geo.setdefault(str(e["episode_id"]), []).append((e["info"].get("sound"), e["info"]["geodesic_distance"]))


def route_len(ep):
    c = geo[str(ep["episode"])]
    if len(c) > 1:
        c = [g for g in c if g[0] == ep.get("sound")] or c
        assert len({g[1] for g in c}) == 1, ep["episode"]
    return c[0][1]


pol = ft.LADDERS["unheard"][4][1]["MP3D"]
ctl = ft.LADDERS["unheard"][5][1]["MP3D"]
bins = [0, 10, 15, 20, 30, 1e9]
blab = ["<10", "10–15", "15–20", "20–30", ">30"]
rng = np.random.default_rng(0)
for spec, col, name, off in ((pol, GREY, "policy alone", -0.06), (ctl, BLUE, "localise-then-plan", 0.06)):
    d, s = [], []
    for seed in spec[3].split():
        for ep in episodes(spec, seed):
            d.append(route_len(ep)); s.append(ep["success"])
    d, s = np.array(d), np.array(s, float)
    idx = np.digitize(d, bins) - 1
    mu, lo, hi, n = [], [], [], []
    for b in range(len(blab)):
        v = s[idx == b]; k, m = v.sum(), len(v)
        # Wilson 95% interval, pooled over 3 seeds
        z = 1.96; p = k / m; c = (p + z * z / (2 * m)) / (1 + z * z / m)
        h = z * math.sqrt(p * (1 - p) / m + z * z / (4 * m * m)) / (1 + z * z / m)
        mu.append(100 * p); lo.append(100 * (c - h)); hi.append(100 * (c + h)); n.append(m)
    xb = np.arange(len(blab)) + off
    axb.errorbar(xb, mu, yerr=[np.array(mu) - lo, np.array(hi) - mu], color=col, lw=1.0, marker="o", ms=3,
                 capsize=1.2, elinewidth=0.6, zorder=3)
    report[f"b {name}"] = [round(v, 1) for v in mu]
    report["b n"] = n
axb.text(4.1, report["b localise-then-plan"][-1] + 4, "localise-then-plan", color=BLUE, fontsize=6, ha="right", va="bottom")
axb.text(4.1, report["b policy alone"][-1] - 6, "policy alone", color=GREY, fontsize=6, ha="right", va="top")
for i, m in enumerate(report["b n"]):
    axb.text(i, 2, f"n={m}", color=GREY, fontsize=5, ha="center", va="bottom", alpha=0.85)
axb.set_xticks(range(len(blab)))
axb.set_xticklabels(blab)
axb.set_xlim(-0.4, 4.4)
axb.set_ylim(0, 105)
axb.set_xlabel("Geodesic route length (m), MP3D unheard")
axb.set_ylabel("Success rate (%)")
style(axb)

# (c) localisation error vs step
T = 60
for ds, spec, col in (("Replica", ft.LADDERS["unheard"][6][1]["Replica"], BLUE), ("MP3D", ctl, GREY)):
    errs = []
    for seed in spec[3].split():
        errs += [ep["planner"]["est_err_m"] for ep in episodes(spec, seed)]
    M = np.full((len(errs), T + 1), np.nan)
    for i, e in enumerate(errs):
        M[i, :min(len(e), T + 1)] = e[:T + 1]
    alive = (~np.isnan(M)).sum(0)
    q1, med, q3 = (np.nanpercentile(M, q, axis=0) for q in (25, 50, 75))
    keep = alive >= 0.1 * len(errs)  # draw only while >=10% of episodes still running
    t = np.arange(T + 1)[keep]
    axc.fill_between(t, q1[keep], q3[keep], color=col, alpha=0.18, lw=0)
    axc.plot(t, med[keep], color=col, lw=1.0)
    report[f"c {ds}"] = dict(n=len(errs), med={k: round(float(med[k]), 2) for k in (0, 10, 30)},
                              alive={k: int(alive[k]) for k in (0, 10, 30)}, last=int(t[-1]))
axc.text(60, 0.15, "Replica", color=BLUE, fontsize=6.5, fontweight="bold", ha="right", va="bottom")
axc.text(59, 3.3, "MP3D", color=GREY, fontsize=6.5, fontweight="bold", ha="right", va="bottom")
axc.text(59, 13.5, "median, IQR band\n3 seeds × 1000 ep.", color=INK, fontsize=5.5, ha="right", va="top")
axc.set_xlabel("Step since episode start (unheard)")
axc.set_ylabel("Source-estimate error (m)")
axc.set_xlim(0, T)
axc.set_ylim(0, None)
style(axc)

for ax, tag in ((axa, "(a)"), (axb, "(b)"), (axc, "(c)")):
    ax.text(-0.02, 1.04, tag, transform=ax.transAxes, fontsize=8, fontweight="bold", ha="right", va="bottom")
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT)
print(json.dumps(report, indent=1))
