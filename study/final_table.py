"""Final test table under the upstream protocol (sampled actions, temperature 1, best.pth chosen
on validation), plus paired comparisons of candidate variants against the configuration they
modify. Reads the per-episode metrics.json written by study/eval_split.sh; missing results are
listed, never filled in.

Usage: python3 study/final_table.py [--runs <diag-decoding-v1 dir>] [--json out.json]
"""

import argparse
import json
import math
import statistics as st
from pathlib import Path

RUNS = "/gpfs/scratch/th3482/projects/soundspaces_avnav/runs/diag-decoding-v1"
# A "results dir" starting with "run:" names a training-run group whose in-run sampled (T=1)
# test lives at <runs>/../<group>/<config>-<seed>/test-sampled-<heard|unheard>/metrics.json.
# A "results dir" of "loc:" reads the localise-then-plan finals (study/evaluate.py --planner, written by
# runs/diag-loc-v1/final-*.sh): <runs>/../diag-loc-v1/<config with {seed} filled>/test<split>/metrics.json,
# split H = multi-sound heard, U = unheard, T = telephone (the published "heard" task).
T_CRIT = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}  # two-sided 95% t quantiles by df

# column -> (results dir, test split label, configuration of "Ours", seeds)
OURS = {
    "Replica heard": ("results-tel2-T1", "T", "tel_cnnbin_gru2_map", "101 202 303"),
    "Replica unheard": ("results-v100-T1", "U", "bin_gru2_map", "101 202 303 404 505"),
    "MP3D heard": ("results-tel2-T1", "T", "mp3d_tel_cnnbin_gru2_map_ent02", "101 202 303"),
    "MP3D unheard": ("results-mp3d-T1", "U", "mp3d_bin_gru2_map_ent02", "101 202 303"),
}
# Localise-then-plan agent (policy with goal head + belief over source cells + planner on the agent's
# own depth map); configurations fixed on validation before any test run. Replica = v2 (the 10th
# validation candidate: robust likelihood, aux heads of the other two seeds, handover 0.5 m, STOP gate).
# Heard (telephone) column: telephone-trained aux policies (runs/tel-5m-v2, commit b58b7ce), as in the
# published heard protocol; arm chosen by mean val_telephone SPL (Replica comb, MP3D final), tested once.
# Replica heard (2026-12-10, round 4, commit 011745f): comb + --edge-cost 4 (depth-marked wall edges between
# navigation nodes in the planner's map; C chosen on the true-goal val diagnostic, adopted on val_telephone
# +1.24 [+0.67,+1.82] vs comb, tested once). Its comb predecessor stays in the heard ladder.
OURS_LOC_COMB_HEARD = ("loc:", "T", "testtelaux-b58b7ce/traux1-{seed}-comb", "101 202 303")
# Round 6 (2026-12-10): the same --edge-cost 4 added to the other columns, adopted per column iff val paired CI > 0:
# Replica unheard adopted (val +1.06 [+0.11,+1.98]; test once +0.30 [-0.29,+0.93]); MP3D heard (+0.62 [-0.20,+1.45]) and
# MP3D unheard (+0.59 [-0.50,+1.67]) not adopted.
OURS_LOC_COMB_UNHEARD = ("loc:", "U", "final-replica2-522cb28/raux1-{seed}-comb", "101 202 303")
# Round 11 (2026-12-10, commit ea2b07b): Replica heard adds level evidence to the belief (--level-model 0.694 9.71, fitted
# on 360 training-scene episodes): val +0.35 [+0.09,+0.65] vs edge4 (14th candidate) -> adopted; test once +0.15 [-0.04,+0.35].
OURS_LOC_EDGE_HEARD = ("loc:", "T", "testtelr4-011745f/traux1-{seed}-edge4", "101 202 303")
OURS_LOC = {
    "Replica heard": ("loc:", "T", "testtelr11-ea2b07b/traux1-{seed}-edge4-lev", "101 202 303"),
    "Replica unheard": ("loc:", "U", "testedge-011745f/raux1-{seed}-edge4", "101 202 303"),
    "MP3D heard": ("loc:", "T", "testtelaux-b58b7ce/taux1-{seed}-final", "101 202 303"),
    "MP3D unheard": ("loc:", "U", "final-83a74d4/aux1-{seed}-belief", "101 202 303"),
}
# The multi-sound localise-then-plan models (never trained on the telephone) on the telephone test.
OURS_LOC_MULTI_TEL = {
    "Replica heard": ("loc:", "T", "final-tel/raux1-{seed}-final", "101 202 303"),
    "MP3D heard": ("loc:", "T", "final-tel/aux1-{seed}-final", "101 202 303"),
}
# Same checkpoints without the planner (policy alone).
OURS_LOC_POLICY = {
    "Replica heard": ("loc:", "T", "testtelaux-b58b7ce/traux1-{seed}-none", "101 202 303"),
    "Replica unheard": ("loc:", "U", "final-replica-83a74d4/raux1-{seed}-none", "101 202 303"),
    "MP3D heard": ("loc:", "T", "testtelaux-b58b7ce/taux1-{seed}-none", "101 202 303"),
    "MP3D unheard": ("loc:", "U", "final-83a74d4/aux1-{seed}-none", "101 202 303"),
}
BASELINE = {
    "Replica heard": ("results-tel2-T1", "T", "tel_baseline", "101 202 303"),
    # no V100 baseline run exists; the A100 screening group has the same recipe (5 seeds)
    "Replica unheard": ("run:screen-5m-v1", "U", "baseline", "101 202 303 404 505"),
    "MP3D heard": ("results-tel2-T1", "T", "mp3d_tel_baseline", "101 202 303"),
    "MP3D unheard": ("results-mp3d-T1", "U", "mp3d_baseline", "101 202 303"),
}
# (name, column, results dir, split, candidate config, control config)
CANDIDATES = [
    # waypoints v1 (*_wp) abandoned 2026-12-07: premature STOP, val SPL < 1 at 200k and 400k decisions
    # waypoints v2/v3 (masked executor) abandoned 2026-12-08: oracle ceiling SPL 49.9 < reactive policy
    ("waypoints v4 (warm start, unmasked)", "MP3D heard", "results-tel2-T1", "T",
     "mp3d_tel_cnnbin_gru2_mapd_ent02_wpni", "mp3d_tel_cnnbin_gru2_map_ent02"),
    # waypoints v4 multi-sound abandoned 2026-12-08 at ~0.5M decisions (validation SPL 13-24)
    # waypoints v5 (*_wph) cancelled 2026-12-08: per-decision discount favours waypoints (val SPL 26-41)
    ("waypoints v6 (hybrid, semi-Markov discount, entropy 0.005)", "MP3D heard", "results-tel2-T1", "T",
     "mp3d_tel_cnnbin_gru2_mapd_ent02_whs", "mp3d_tel_cnnbin_gru2_map_ent02"),
    ("waypoints v6 (hybrid, semi-Markov discount, entropy 0.005)", "MP3D unheard", "results-mp3d-T1", "U",
     "mp3d_bin_gru2_mapd_ent02_whs", "mp3d_bin_gru2_map_ent02"),
    ("waypoints v7 (waypoint choice by DAgger on privileged labels)", "MP3D heard", "results-tel2-T1", "T",
     "mp3d_tel_cnnbin_gru2_mapd_ent02_wpd", "mp3d_tel_cnnbin_gru2_map_ent02"),
    ("waypoints v7 (waypoint choice by DAgger on privileged labels)", "MP3D unheard", "results-mp3d-T1", "U",
     "mp3d_bin_gru2_mapd_ent02_wpd", "mp3d_bin_gru2_map_ent02"),
    ("v6 control: policy continued 1M steps at entropy 0.005", "MP3D heard", "results-tel2-T1", "T",
     "mp3d_tel_cnnbin_gru2_mapd_ent02_ft005", "mp3d_tel_cnnbin_gru2_map_ent02"),
    ("v6 control: policy continued 1M steps at entropy 0.005", "MP3D unheard", "results-mp3d-T1", "U",
     "mp3d_bin_gru2_mapd_ent02_ft005", "mp3d_bin_gru2_map_ent02"),
    ("novelty bonus", "MP3D heard", "results-tel2-T1", "T",
     "mp3d_tel_cnnbin_gru2_map_ent02_nov", "mp3d_tel_cnnbin_gru2_map_ent02"),
    ("novelty bonus", "MP3D unheard", "results-mp3d-T1", "U",
     "mp3d_bin_gru2_map_ent02_nov", "mp3d_bin_gru2_map_ent02"),
    ("scene-weighted sampling", "MP3D heard", "results-tel2-T1", "T",
     "mp3d_tel_cnnbin_gru2_map_ent02_sw", "mp3d_tel_cnnbin_gru2_map_ent02"),
    ("scene-weighted sampling", "MP3D unheard", "results-mp3d-T1", "U",
     "mp3d_bin_gru2_map_ent02_sw", "mp3d_bin_gru2_map_ent02"),
    ("depth walls in map", "MP3D heard", "results-tel2-T1", "T",
     "mp3d_tel_cnnbin_gru2_mapd_ent02", "mp3d_tel_cnnbin_gru2_map_ent02"),
    ("depth walls in map", "MP3D unheard", "results-mp3d-T1", "U",
     "mp3d_bin_gru2_mapd_ent02", "mp3d_bin_gru2_map_ent02"),
]
# Ablation ladders: each row adds one change to the row above; paired by seed id with the row above.
R5 = "101 202 303 404 505"
LADDERS = {
    "unheard": [
        ("AV-Nav baseline (trained by us)", {"Replica": ("run:screen-5m-v1", "U", "baseline", R5),
                                             "MP3D": ("results-mp3d-T1", "U", "mp3d_baseline", "101 202 303")}),
        ("+ binaural cues", {"Replica": ("results-v100-T1", "U", "aud_binaural", R5),
                             "MP3D": ("results-mp3d-T1", "U", "mp3d_aud_binaural", "101 202 303")}),
        ("+ spatial map + 2-layer GRU", {"Replica": ("results-v100-T1", "U", "bin_gru2_map", R5),
                                         "MP3D": ("results-mp3d-T1", "U", "mp3d_bin_gru2_map", "101 202 303")}),
        ("+ entropy chosen on validation", {"Replica": ("results-v100-T1", "U", "bin_gru2_map", R5),
                                            "MP3D": ("results-mp3d-T1", "U", "mp3d_bin_gru2_map_ent02", "101 202 303")}),
        ("+ goal head (policy alone)", {"Replica": OURS_LOC_POLICY["Replica unheard"][:3] + ("101 202 303",),
                                        "MP3D": OURS_LOC_POLICY["MP3D unheard"][:3] + ("101 202 303",)}),
        ("+ localise & plan", {"Replica": OURS_LOC_COMB_UNHEARD, "MP3D": OURS_LOC["MP3D unheard"]}),
        ("+ wall edges in the planner's map", {"Replica": OURS_LOC["Replica unheard"]}),
    ],
    "heard": [
        ("AV-Nav baseline (trained by us)", {"Replica": ("results-tel2-T1", "T", "tel_baseline", "101 202 303"),
                                             "MP3D": ("results-tel2-T1", "T", "mp3d_tel_baseline", "101 202 303")}),
        ("binaural cues + spatial map + 2-layer GRU", {"Replica": ("results-tel2-T1", "T", "tel_bin_gru2_map", "101 202 303"),
                                                       "MP3D": ("results-tel2-T1", "T", "mp3d_tel_bin_gru2_map", "101 202 303")}),
        ("+ spectrogram CNN kept", {"Replica": ("results-tel2-T1", "T", "tel_cnnbin_gru2_map", "101 202 303"),
                                    "MP3D": ("results-tel2-T1", "T", "mp3d_tel_cnnbin_gru2_map", "101 202 303")}),
        ("+ entropy chosen on validation", {"Replica": ("results-tel2-T1", "T", "tel_cnnbin_gru2_map", "101 202 303"),
                                            "MP3D": ("results-tel2-T1", "T", "mp3d_tel_cnnbin_gru2_map_ent02", "101 202 303")}),
        ("+ goal head (policy alone)", {"Replica": OURS_LOC_POLICY["Replica heard"],
                                        "MP3D": OURS_LOC_POLICY["MP3D heard"]}),
        ("+ localise & plan", {"Replica": OURS_LOC_COMB_HEARD, "MP3D": OURS_LOC["MP3D heard"]}),
        ("+ wall edges in the planner's map", {"Replica": OURS_LOC_EDGE_HEARD}),
        ("+ level evidence in the belief", {"Replica": OURS_LOC["Replica heard"]}),
    ],
}

# 20M-step runs are separate runs with their own seeds; compared unpaired-by-seed-id below.
LONG = [
    ("20M steps", "MP3D heard", "results-tel20-T1", "T", "mp3d_tel_cnnbin_gru2_map_ent05",
     "results-tel2-T1", "mp3d_tel_cnnbin_gru2_map_ent05"),
    ("20M steps", "MP3D unheard", "results-mp3d20-T1", "U", "mp3d_bin_gru2_map_ent02",
     "results-mp3d-T1", "mp3d_bin_gru2_map_ent02"),
]


def load(runs, results, config, seed, split):
    if results == "loc:":
        path = Path(runs).parent / "diag-loc-v1" / config.format(seed=seed) / f"test{split}" / "metrics.json"
    elif results.startswith("run:"):
        name = {"H": "heard", "U": "unheard"}[split]
        path = Path(runs).parent / results[4:] / f"{config}-{seed}" / f"test-sampled-{name}" / "metrics.json"
    else:
        path = Path(runs) / results / f"{config}-{seed}" / "best" / f"test{split}-T1.0proto" / "metrics.json"
    if not path.exists():
        return None
    s = json.loads(path.read_text())["summary"]
    return 100 * s["spl"], 100 * s["success"], s["episodes"]


def per_seed(runs, results, config, seeds, split):
    out = {seed: load(runs, results, config, seed, split) for seed in seeds}
    return {k: v for k, v in out.items() if v}, [k for k, v in out.items() if not v]


def interval(diffs):
    m = st.mean(diffs)
    if len(diffs) < 2:
        return m, float("nan")
    return m, T_CRIT.get(len(diffs) - 1, 2.0) * st.stdev(diffs) / math.sqrt(len(diffs))


def fmt_cell(values):
    if not values:
        return "—"
    spl = st.mean(v[0] for v in values)
    sr = st.mean(v[1] for v in values)
    return f"{spl:.1f} ({sr:.1f}) n={len(values)}"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", default=RUNS)
    p.add_argument("--json")
    a = p.parse_args()
    report = {"main": {}, "candidates": [], "missing": []}

    print("## Test SPL (SR), mean over seeds, T=1, best.pth\n")
    print("| Row | " + " | ".join(OURS) + " |")
    print("| --- |" + " ---: |" * len(OURS))
    for row, table in (("AV-Nav, trained by us", BASELINE), ("Ours (policy, Dec 7)", OURS),
                       ("Ours: goal-head policy alone", OURS_LOC_POLICY), ("Ours: localise-then-plan", OURS_LOC)):
        cells = []
        for col, (results, split, config, seeds) in table.items():
            got, missing = per_seed(a.runs, results, config, seeds.split(), split)
            report["main"][f"{row}|{col}"] = {"config": config, "seeds": got}
            report["missing"] += [f"{results}/{config}-{s} test{split}" for s in missing]
            cells.append(fmt_cell(list(got.values())))
        print(f"| {row} | " + " | ".join(cells) + " |")
    cells = []
    for col, (results, split, config, seeds) in OURS_LOC_MULTI_TEL.items():
        got, missing = per_seed(a.runs, results, config, seeds.split(), split)
        report["main"][f"multi-sound localise-then-plan on telephone|{col}"] = {"config": config, "seeds": got}
        cells.append(f"{col} {fmt_cell(list(got.values()))}")
    print("\nMulti-sound localise-then-plan models (never trained on the telephone) on the telephone test: "
          + "; ".join(cells))

    for task, rows in LADDERS.items():
        print(f"\n## Ladder ({task}); Δ vs row above, paired by seed, 95% t-interval\n")
        print("| Configuration | Replica | MP3D |\n| --- | ---: | ---: |")
        prev = {}
        for label, cols in rows:
            cells = []
            for col in ("Replica", "MP3D"):
                if col not in cols:
                    cells.append("—")
                    continue
                results, split, config, seeds = cols[col]
                got, missing = per_seed(a.runs, results, config, seeds.split(), split)
                report["missing"] += [f"{results}/{config}-{s} test{split}" for s in missing]
                cell = f"{st.mean(v[0] for v in got.values()):.1f}" if got else "—"
                common = sorted(set(got) & set(prev[col][1])) if col in prev else []
                if common and prev[col][0] != (results, config):
                    m, h = interval([got[s][0] - prev[col][1][s][0] for s in common])
                    cell += f" ({m:+.1f} ± {h:.1f}{'*' if abs(m) > h else ''}, n={len(common)})"
                prev[col] = ((results, config), got)
                cells.append(cell)
            print(f"| {label} | " + " | ".join(cells) + " |")

    print("\n## Candidates vs. the configuration they modify (paired by seed, test SPL)\n")
    print("| Change | Column | Candidate SPL (SR) | Control SPL | Δ SPL ± 95% | seeds |")
    print("| --- | --- | ---: | ---: | ---: | ---: |")
    for name, col, results, split, cand, ctrl in CANDIDATES:
        c, cm = per_seed(a.runs, results, cand, ["101", "202", "303"], split)
        b, _ = per_seed(a.runs, results, ctrl, ["101", "202", "303"], split)
        seeds = sorted(set(c) & set(b))
        if not seeds:
            report["missing"] += [f"{results}/{cand}-{s} test{split}" for s in cm]
            print(f"| {name} | {col} | — | — | pending | 0 |")
            continue
        d = [c[s][0] - b[s][0] for s in seeds]
        m, h = interval(d)
        star = "*" if not math.isnan(h) and abs(m) > h else ""
        print(f"| {name} | {col} | {fmt_cell([c[s] for s in seeds])} | "
              f"{st.mean(b[s][0] for s in seeds):.1f} | {m:+.1f} ± {h:.1f}{star} | {len(seeds)} |")
        report["candidates"].append({"name": name, "column": col, "candidate": cand, "control": ctrl,
                                     "seeds": seeds, "diffs": d, "mean": m, "half": h})

    print("\n## Longer training (separate runs, same seed ids)\n")
    for name, col, results, split, cand, cres, ctrl in LONG:
        c, _ = per_seed(a.runs, results, cand, ["101", "202", "303"], split)
        b, _ = per_seed(a.runs, cres, ctrl, ["101", "202", "303"], split)
        seeds = sorted(set(c) & set(b))
        if not seeds:
            print(f"- {name}, {col}: pending")
            continue
        m, h = interval([c[s][0] - b[s][0] for s in seeds])
        print(f"- {name}, {col}: {fmt_cell([c[s] for s in seeds])} vs 5M {fmt_cell([b[s] for s in seeds])}; "
              f"Δ {m:+.1f} ± {h:.1f}")

    if report["missing"]:
        print("\nMissing results:\n" + "\n".join(f"- {x}" for x in report["missing"]))
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
