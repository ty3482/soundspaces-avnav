"""Analysis figure: (a) unheard ablation ladder per seed, (b) MP3D unheard success vs route length,
policy alone vs localise-then-plan (same checkpoints/episodes), (c) belief localisation error vs step.
All numbers are read from per-episode metrics.json; nothing is smoothed or filled in."""
import gzip, json, math, sys
from pathlib import Path
import numpy as np
import style as S
from style import plt

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "study"))
import final_table as ft  # noqa: E402

RUNS = ft.RUNS
OUT = REPO / "final_report" / "figures" / "fig_analysis.pdf"
SPLIT_MP3D = "/gpfs/scratch/th3482/projects/soundspaces_avnav/data/replica-v1/datasets/audionav/mp3d/v1/test_multiple_unheard/test_multiple_unheard.json.gz"
BLUE, GREY, INK, HAIR = S.BLUE, S.GREY, S.INK, S.HAIR


def path_of(results, config, seed, split):
    if results == "loc:":
        return Path(RUNS).parent / "diag-loc-v1" / config.format(seed=seed) / f"test{split}" / "metrics.json"
    if results.startswith("run:"):
        return Path(RUNS).parent / results[4:] / f"{config}-{seed}" / "test-sampled-unheard" / "metrics.json"
    return Path(RUNS) / results / f"{config}-{seed}" / "best" / f"test{split}-T1.0proto" / "metrics.json"


def episodes(spec, seed):
    results, split, config, _ = spec
    return json.loads(path_of(results, config, seed, split).read_text())["episodes"]


fig = plt.figure(figsize=(6.875, 2.0))
gs = fig.add_gridspec(1, 3, width_ratios=[1.5, 1.0, 1.0], wspace=0.30, left=0.052, right=0.984, bottom=0.215, top=0.90)
axa, axb, axc = (fig.add_subplot(gs[i]) for i in range(3))
report = {}

# (a) ladder
L = ft.LADDERS["unheard"]
# last step = final controller per dataset (Replica: + wall edges, the README Section 2 entry 90.2; MP3D: localise & plan)
rows = [(r[0], dict(r[1])) for r in L[:6]]
rows[5][1]["Replica"] = L[6][1]["Replica"]
labels = ["AV-Nav\nbaseline", "+ binaural\ncues", "+ map,\nGRU ×2", "+ entropy\nfrom val.", "+ goal\nhead", "+ localise-\nthen-plan"]
x = np.arange(len(rows))
for ds, col, pub, off in (("Replica", BLUE, 63.3, -0.07), ("MP3D", GREY, 52.2, 0.07)):
    means = []
    for i, (_, spec) in enumerate(rows):
        res, split, cfg, seeds = spec[ds]
        vals = [100 * json.loads(path_of(res, cfg, s, split).read_text())["summary"]["spl"] for s in seeds.split()
                if path_of(res, cfg, s, split).exists()]
        means.append(np.mean(vals))
        axa.scatter(np.full(len(vals), i + off), vals, s=5, color=col, alpha=0.45, lw=0, zorder=3)
    report[f"a {ds}"] = [round(m, 1) for m in means]
    axa.plot(x + off, means, color=col, lw=1.2, marker="o", ms=3.6, mec="white", mew=0.5, zorder=4)
    axa.plot([-0.4, 6.45], [pub, pub], color=col, lw=0.7, ls=(0, (3, 2)), zorder=1)
    axa.text(6.45, pub + 1.0, f"best published {pub}", color=col, fontsize=5.8, ha="right", va="bottom")
    axa.text(5.22 + off, means[-1], f"{ds} {means[-1]:.1f}", color=col, fontsize=6.6, ha="left", va="center", fontweight="bold")
axa.set_xticks(x)
axa.set_xticklabels(labels, fontsize=5.6, linespacing=1.0)
axa.set_xlim(-0.4, 6.45)
axa.set_ylim(15, 100)
axa.set_yticks([20, 40, 60, 80, 100])
axa.set_ylabel("Test SPL (%)")
S.clean_axes(axa)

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
    axb.errorbar(xb, mu, yerr=[np.array(mu) - lo, np.array(hi) - mu], color=col, lw=1.2, marker="o", ms=3.6, mec="white",
                 mew=0.5, capsize=1.3, elinewidth=0.6, zorder=3)
    report[f"b {name}"] = [round(v, 1) for v in mu]
    report["b n"] = n
lp, pa = report["b localise-then-plan"], report["b policy alone"]
axb.text(3.0, lp[3] + 3.5, "localise-then-plan", color=BLUE, fontsize=6.2, ha="right", va="bottom", fontweight="bold")
axb.text(3.0, pa[3] - 7.5, "policy alone", color=GREY, fontsize=6.2, ha="right", va="top", fontweight="bold")
axb.text(4.2, lp[4] - 4, f"{lp[4]:.1f}", color=BLUE, fontsize=6.2, ha="center", va="top")
axb.text(4.2, pa[4] - 5, f"{pa[4]:.1f}", color=GREY, fontsize=6.2, ha="center", va="top")
for i, m in enumerate(report["b n"]):
    axb.text(i, 2, f"n = {m}", color=GREY, fontsize=5, ha="center", va="bottom")
axb.set_xticks(range(len(blab)))
axb.set_xticklabels(blab)
axb.set_xlim(-0.45, 4.55)
axb.set_ylim(0, 106)
axb.set_yticks([0, 20, 40, 60, 80, 100])
axb.set_xlabel("Shortest route length (m), MP3D")
axb.set_ylabel("Success rate (%)")
S.clean_axes(axb)

# (c) localisation error against episode progress: every episode contributes at every progress value
F = np.linspace(0, 1, 41)
for ds, spec, col in (("MP3D", ctl, GREY), ("Replica", ft.LADDERS["unheard"][6][1]["Replica"], BLUE)):
    errs = []
    for seed in spec[3].split():
        errs += [np.asarray(ep["planner"]["est_err_m"], float) for ep in episodes(spec, seed) if len(ep["planner"]["est_err_m"]) > 1]
    M = np.stack([e[np.round(F * (len(e) - 1)).astype(int)] for e in errs])
    q1, q3 = (np.percentile(M, q, axis=0) for q in (25, 75))
    mean = M.mean(0)   # distances are multiples of the grid step, so the mean is smoother than the median
    print("(c)", ds, len(errs), "episodes; mean error at start / end: %.3f / %.3f m" % (mean[0], mean[-1]))
    axc.fill_between(100 * F, q1, q3, color=col, alpha=0.16, lw=0)
    axc.plot(100 * F, mean, color=col, lw=1.2)
    report[f"c {ds}"] = dict(n=len(errs), mean_at={int(100 * f): round(float(mean[i]), 2) for i, f in enumerate(F) if i % 10 == 0},
                              q3_at={int(100 * f): round(float(q3[i]), 2) for i, f in enumerate(F) if i % 10 == 0})
    axc.text(30, mean[12] + (1.5 if ds == "MP3D" else -0.75), ds, color=col, fontsize=6.6, fontweight="bold",
             ha="left", va="bottom" if ds == "MP3D" else "top")
axc.text(99, 14.5, "mean (line),\ninter-quartile range (band)", color=S.DGREY, fontsize=5.6, ha="right", va="top", linespacing=1.05)
axc.set_xlabel("Episode progress (% of its steps)")
axc.set_ylabel("Error of source estimate (m)")
axc.set_xlim(0, 100)
axc.set_xticks([0, 25, 50, 75, 100])
axc.set_ylim(0, 16)
axc.set_yticks([0, 5, 10, 15])
S.clean_axes(axc)

for ax, t in ((axa, "(a)"), (axb, "(b)"), (axc, "(c)")):
    ax.text(0.0, 1.035, t, transform=ax.transAxes, fontsize=8, fontweight="bold", ha="right", va="bottom", color=INK)
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT)
print(json.dumps(report, indent=1))
