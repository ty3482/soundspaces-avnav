"""Generate LaTeX macros, tables and figures for the final report from results/results.json.

Run with any Python that has matplotlib (the frozen study env has 3.7.5):
    python -I final_report/make_assets.py
"""
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
D = json.load(open(HERE / "results/results.json"))
A = D["agg"]
GEN = HERE / "generated"
FIG = HERE / "figures"
GEN.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)
VARS = ["baseline", "vision", "audio", "memory", "training", "combined"]
NAME = {"baseline": "Baseline (AV-Nav)", "vision": "Vision: DINOv2", "audio": "Audio: WavJEPA",
        "memory": "Memory: Transformer", "training": "Training: BC+PPO", "combined": "All four"}
SHORT = {"baseline": "Baseline", "vision": "DINOv2", "audio": "WavJEPA", "memory": "Transformer",
         "training": "BC+PPO", "combined": "All four"}
COL = {"baseline": "#4a463f", "vision": "#2f74b5", "audio": "#d4711f", "memory": "#2a8a7a",
       "training": "#a8861a", "combined": "#a8432f"}
T95 = 4.303 / math.sqrt(3)
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})


def g(key, v=None):
    o = A.get(key, {})
    return o.get(v) if v else o


def pm(o, d=1):
    return "--" if not o else f"{o['mean']:.{d}f}\\,$\\pm$\\,{o['sd']:.{d}f}"


def spm(o, d=1):
    if not o:
        return "--"
    m = o["mean"]
    s = f"{'+' if m > 0 else '$-$' if m < 0 else ''}{abs(m):.{d}f}\\,$\\pm$\\,{o['sd']:.{d}f}"
    return f"\\textbf{{{s}}}" if abs(m) > T95 * o["sd"] else s


def have_sampled():
    return all(v in g("sampled.unheard.spl") for v in VARS)


# ---------------- macros ----------------
counts = D["scene_counts"]
tot = sum(counts.values())
top2 = sorted(counts.values(), reverse=True)[:2]
mac = {
    "SceneShareTop": f"{100 * sum(top2) / tot:.1f}",
    "SceneA": str(counts["apartment_1"]), "SceneB": str(counts["frl_apartment_4"]),
    "OfficialSuccess": f"{100 * D['official_sanity']['success']:.1f}",
    "OfficialSPL": f"{100 * D['official_sanity']['spl']:.1f}",
    "FormalGPUh": f"{sum(r['gpu_hours'] for r in D['runs'].values()):.1f}",
}
acc = HERE / "results/sampled_accounting.tsv"
if acc.is_file():
    rows = list(csv.DictReader(open(acc), delimiter="\t"))
    mac["SampledGPUh"] = f"{sum(float(r['gpu_hours']) for r in rows):.1f}"
else:
    mac["SampledGPUh"] = "\\TODO{pending}"


def mput(name, key, v, d=1, signed=False, abs_=False):
    o = g(key, v)
    if not o:
        mac[name] = "\\TODO{pending}"
        return
    m = abs(o["mean"]) if abs_ else o["mean"]
    if signed:
        mac[name] = f"{'+' if m > 0 else '$-$'}{abs(m):.{d}f}"
    else:
        mac[name] = f"{m:.{d}f}"
    mac[name + "Sd"] = f"{o['sd']:.{d}f}"


for proto, pre in (("", "G"), ("sampled.", "S")):
    for sp, sh in (("heard", "H"), ("unheard", "U")):
        for v in VARS:
            cap = v.capitalize()
            mput(f"{pre}{sh}Succ{cap}", f"{proto}{sp}.success", v)
            mput(f"{pre}{sh}Spl{cap}", f"{proto}{sp}.spl", v)
            mput(f"{pre}{sh}Timeout{cap}", f"{proto}{sp}.timeout", v)
            mput(f"{pre}{sh}Failstop{cap}", f"{proto}{sp}.failstop", v)
            if v != "baseline":
                mput(f"{pre}{sh}Dspl{cap}", f"{proto}{sp}.dspl", v, signed=True)
for v in VARS:
    mput(f"TrainSucc{v.capitalize()}", "train_success_end", v)
    mput(f"Gpu{v.capitalize()}", "gpu", v)
def signed(x, d=1):
    return f"{'+' if x > 0 else '$-$' if x < 0 else ''}{abs(x):.{d}f}"


for sp, sh in (("heard", "H"), ("unheard", "U")):
    for proto, pre in (("", "G"), ("sampled.", "S")):
        o = A.get(f"{proto}{sp}.additive_resid")
        if o:
            mac[f"{pre}{sh}Resid"] = signed(o["mean"])
            mac[f"{pre}{sh}ResidSd"] = f"{o['sd']:.1f}"
            mac[f"{pre}{sh}ResidSeeds"] = ", ".join(signed(x) for x in o["by_seed"])
    o = A.get(f"sampled.{sp}.dspl", {}).get("audio")
    if o:
        mac[f"S{sh}DsplAudioSeeds"] = ", ".join(signed(x) for x in o["by_seed"])
# step traces (seed 101, unheard) and evaluation-seed noise
T = D.get("traces", {})
tg = T.get("baseline-101-unheard-greedy-2027", {})
ts = T.get("baseline-101-unheard-sampled-2027", {})
if tg:
    c = tg["categories_pct"]
    mac["TrWall"] = f"{c.get('walk_into_wall', 0):.1f}"
    mac["TrFlip"] = f"{c.get('left_right_flip', 0):.1f}"
    mac["TrOtherPlace"] = f"{c.get('other_in_place', 0):.1f}"
    mac["TrInPlace"] = f"{c.get('walk_into_wall', 0) + c.get('left_right_flip', 0) + c.get('other_in_place', 0):.1f}"
    mac["TrFirstStuck"] = f"{tg['timeout_median_step_first_stuck']:.0f}"
if ts:
    mac["TrSampledThroughGoal"] = f"{ts['timeouts_that_passed_through_goal_pct']:.0f}"
noise = T.get("eval_seed_noise_baseline101_unheard_spl")
if noise:
    mac["EvalNoiseSd"] = f"{noise['sd']:.2f}"
    mac["EvalNoiseVals"] = ", ".join(f"{x:.1f}" for x in noise["values"])
# checkpoint re-selection under sampled validation
rs = D.get("reselect", {})
pairs = {k: v for k, v in rs.items() if "best.val" in v and "last.val" in v}
mac["ReselN"] = str(len(pairs))
mac["ReselLast"] = str(sum(v["last.val"] > v["best.val"] for v in pairs.values()))
for sp, sh in (("heard", "H"), ("unheard", "U")):
    for v in VARS[1:]:
        o = A.get(f"sel.{sp}.dspl", {}).get(v)
        if o:
            mac[f"Sel{sh}Dspl{v.capitalize()}"] = signed(o["mean"])
            mac[f"Sel{sh}Dspl{v.capitalize()}Sd"] = f"{o['sd']:.1f}"
    o = A.get(f"sel.{sp}.spl", {}).get("baseline")
    if o:
        mac[f"Sel{sh}SplBaseline"] = f"{o['mean']:.1f}"
with open(GEN / "macros.tex", "w") as f:
    f.write("% generated by make_assets.py -- do not edit\n")
    for k, v in sorted(mac.items()):
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

# ---------------- tables ----------------
with open(GEN / "tab_configs.tex", "w") as f:
    f.write(r"""\begin{table}[t]\centering\small
\setlength{\tabcolsep}{3pt}
\resizebox{\linewidth}{!}{\begin{tabular}{@{}lllll@{}}\toprule
Config & Vision & Audio & Memory & Training\\\midrule
Baseline & RGB-D CNN & spec.\ CNN & GRU & PPO\\
DINOv2 & \textbf{DINOv2}+depth CNN & spec.\ CNN & GRU & PPO\\
WavJEPA & RGB-D CNN & \textbf{WavJEPA} & GRU & PPO\\
Transformer & RGB-D CNN & spec.\ CNN & \textbf{Transf.} & PPO\\
BC+PPO & RGB-D CNN & spec.\ CNN & GRU & \textbf{BC}+PPO\\
All four & \textbf{DINOv2}+depth & \textbf{WavJEPA} & \textbf{Transf.} & \textbf{BC}+PPO\\\bottomrule
\end{tabular}}
\caption{The six configurations; bold marks the swapped block. Pretrained
encoders are frozen. Every row uses the same PPO settings, 4{,}999{,}500
environment steps and seeds 101/202/303. GPU-hours per seed (training,
validation, greedy tests):
""" + ", ".join(f"{SHORT[v]} {g('gpu', v)['mean']:.1f}" for v in VARS) + r""".}
\label{tab:configs}
\end{table}
""")


def main_table(proto, label, caption):
    p = "sampled." if proto == "sampled" else ""
    lines = [r"\begin{table*}[t]\centering\small", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{@{}l cccc c cccc c@{}}\toprule",
             r"& \multicolumn{5}{c}{Heard sounds} && \multicolumn{4}{c}{Unheard sounds}\\"
             r"\cmidrule(lr){2-6}\cmidrule(l){8-12}",
             r"Config & Success & SPL & SNA & Dist.\,(m) & $\Delta$SPL && Success & SPL & SNA & Dist.\,(m) & $\Delta$SPL\\\midrule"]
    lines[2] = r"\resizebox{\textwidth}{!}{\begin{tabular}{@{}l ccccc c ccccc@{}}\toprule"
    for v in VARS:
        row = [NAME[v]]
        for sp in ("heard", "unheard"):
            row += [pm(g(f"{p}{sp}.success", v)), pm(g(f"{p}{sp}.spl", v)), pm(g(f"{p}{sp}.sna", v)),
                    pm(g(f"{p}{sp}.dtg", v), 2),
                    "--" if v == "baseline" else spm(g(f"{p}{sp}.dspl", v))]
            if sp == "heard":
                row.append("")
        lines.append(" & ".join(row) + r"\\" + (r"\midrule" if v == "baseline" else ""))
    lines += [r"\bottomrule\end{tabular}}", f"\\caption{{{caption}}}", f"\\label{{{label}}}", r"\end{table*}"]
    (GEN / f"tab_{proto}.tex").write_text("\n".join(lines) + "\n")


main_table("sampled", "tab:main",
           "Main results with sampled actions (upstream protocol). Mean\\,$\\pm$\\,sample SD over "
           "3 seeds; 1{,}000 paired test episodes per split. $\\Delta$SPL is the paired difference "
           "to the same-seed baseline; bold marks a clear difference (95\\% paired-$t$ interval "
           "excludes zero).")
main_table("greedy", "tab:greedy",
           "The same checkpoints evaluated with greedy (argmax) actions, as in the original campaign.")

# ---------------- figures ----------------
fig, axes = plt.subplots(1, 2, figsize=(3.35, 1.75), sharey=True)
for ax, sp, title in zip(axes, ("heard", "unheard"), ("Heard", "Unheard")):
    for i, v in enumerate(VARS[1:]):
        for j, (proto, mk, off) in enumerate((("", "o", 0.17), ("sampled.", "s", -0.17))):
            o = g(f"{proto}{sp}.dspl", v)
            if not o:
                continue
            y = -i + off
            ci = T95 * o["sd"]
            face = COL[v] if proto else "white"
            ax.plot([o["mean"] - ci, o["mean"] + ci], [y, y], color=COL[v], lw=1)
            ax.plot(o["mean"], y, mk, ms=4, mfc=face, mec=COL[v], mew=1)
    ax.axvline(0, color="k", lw=0.6)
    ax.set_title(title, fontsize=8)
    ax.set_xlabel(r"$\Delta$SPL vs.\ baseline")
axes[0].set_yticks([-i for i in range(5)])
axes[0].set_yticklabels([SHORT[v] for v in VARS[1:]])
axes[0].plot([], [], "o", mfc="white", mec="k", ms=4, label="greedy")
axes[0].plot([], [], "s", mfc="k", mec="k", ms=4, label="sampled")
axes[0].legend(frameon=False, fontsize=6.5, loc="lower left", handletextpad=0.2)
fig.tight_layout(pad=0.3)
fig.savefig(FIG / "delta.pdf")
plt.close(fig)

fig, ax = plt.subplots(figsize=(3.35, 1.95))
segs = (("success", "success", "#2a8a7a"), ("failstop", "stopped wrong", "#c9a63a"), ("timeout", "timeout (500 steps)", "#cfc9bd"))
ylab = []
y = 0
for v in VARS:
    for proto, tag in (("", "greedy"), ("sampled.", "sampled")):
        left = 0
        for k, lab, c in segs:
            o = g(f"{proto}unheard.{k}", v)
            w = o["mean"] if o else 0
            ax.barh(y, w, left=left, color=c, height=0.8, edgecolor="white", linewidth=0.4,
                    label=lab if (v == "baseline" and proto == "") else None)
            left += w
        ylab.append((y, f"{SHORT[v]} {tag}"))
        y -= 1
    y -= 0.5
ax.set_yticks([a for a, _ in ylab])
ax.set_yticklabels([b for _, b in ylab], fontsize=6.3)
ax.set_xlim(0, 100)
ax.set_xlabel("% of unheard test episodes")
ax.legend(frameon=False, fontsize=6.3, ncol=3, loc="lower center", bbox_to_anchor=(0.4, 1.0), handlelength=1)
fig.tight_layout(pad=0.3)
fig.savefig(FIG / "outcomes.pdf")
plt.close(fig)

fig, ax = plt.subplots(figsize=(3.35, 1.9))
for v in VARS:
    xs, ms, sds = [], [], []
    for i in range(5):
        vals = [D["runs"][f"{v}-{s}"]["val"][i]["spl"] for s in (101, 202, 303)]
        xs.append(D["runs"][f"{v}-101"]["val"][i]["steps"] / 1e6)
        m = sum(vals) / 3
        ms.append(m)
        sds.append(math.sqrt(sum((x - m) ** 2 for x in vals) / 2))
    ax.plot(xs, ms, "-o", color=COL[v], ms=2.5, lw=1.2, label=SHORT[v])
    ax.fill_between(xs, [m - s for m, s in zip(ms, sds)], [m + s for m, s in zip(ms, sds)], color=COL[v], alpha=0.1, lw=0)
ax.set_xlabel("environment steps (M)")
ax.set_ylabel("val. SPL (greedy)")
ax.set_ylim(0, 52)
ax.legend(frameon=False, fontsize=6, ncol=3, loc="lower right", handlelength=1.2)
fig.tight_layout(pad=0.3)
fig.savefig(FIG / "curves.pdf")
plt.close(fig)
print("assets written; sampled complete:", have_sampled())
