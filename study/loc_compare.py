"""Localise-then-plan (evaluate --planner) vs the same policy without planner, paired by episode.

Reads <root>/<prefix>-<seed>-<mode>/<label>/metrics.json (written by runs/diag-loc-v1 jobs) and
prints, per route group (study.val_by_route.geometry), mean SPL / SR of the control (mode none)
and of every other mode, the paired difference pooled over seeds and episodes with a 95%
bootstrap interval (episodes resampled within seed, 10k), plus the planner's share of actions and,
for belief runs, the median localisation error at the last step.

Example:
  python3 -m study.loc_compare /gpfs/scratch/.../runs/diag-loc-v1/val-a3cea8b valH val_multiple
"""

import argparse
import json
import statistics
from pathlib import Path

import numpy as np

from study.val_by_route import geometry

GROUPS = ("all", "short<=20m", "long-straight", "long-mid", "long-bent>1.8")


def load(path):
    return {e["episode"]: e for e in json.load(open(path))["episodes"]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("label")
    p.add_argument("split")
    p.add_argument("--control", help="single-checkpoint mode: compare every run directory with this one")
    p.add_argument("--split-file", help="split .json.gz for the route groups (default: MP3D split by name)")
    args = p.parse_args()
    groups = geometry(args.split, args.split_file)
    runs = {}
    for d in sorted(args.root.glob(f"*/{args.label}/metrics.json")):
        if args.control:
            name = d.parent.parent.name
            runs[("x", "none" if name == args.control else name)] = {"0": load(d)}
            continue
        prefix, seed, mode = d.parent.parent.name.rsplit("-", 2) if d.parent.parent.name.count("-") >= 2 \
            else (d.parent.parent.name.split("-")[0], "0", d.parent.parent.name.split("-")[1])
        runs.setdefault((prefix, mode), {})[seed] = load(d)
    rng = np.random.default_rng(0)
    for (prefix, mode), by_seed in sorted(runs.items()):
        if mode == "none" or (prefix, "none") not in runs:
            continue
        ctrl = runs[(prefix, "none")]
        seeds = sorted(set(by_seed) & set(ctrl))
        if not seeds:
            continue
        print(f"\n{prefix} {mode} vs none  ({args.label}, seeds {','.join(seeds)})")
        print(f"{'group':15s} {'n':>5s} {'SPL none':>9s} {'SPL mode':>9s} {'dSPL [95% CI]':>22s} {'SR none':>8s} {'SR mode':>8s} {'dSR':>6s} {'plan%':>6s}")
        for g in GROUPS:
            diffs, sr, base, new, bsr, frac = [], [], [], [], [], []
            for s in seeds:
                for ep, e in by_seed[s].items():
                    if g != "all" and groups[ep] != g:
                        continue
                    c = ctrl[s][ep]
                    diffs.append((s, e["spl"] - c["spl"]))
                    base.append(c["spl"]); new.append(e["spl"]); bsr.append(c["success"]); sr.append(e["success"])
                    pl = e.get("planner")
                    if pl:
                        frac.append(pl["planner_steps"] / max(pl["steps"], 1))
            if not diffs:
                continue
            per = {}
            for s, d in diffs:
                per.setdefault(s, []).append(d)
            arrays = [np.asarray(v) for v in per.values()]
            stats = []
            for _ in range(10000):
                stats.append(np.concatenate([a[rng.integers(0, len(a), len(a))] for a in arrays]).mean())
            lo, hi = np.percentile(stats, [2.5, 97.5]) * 100
            dm = np.mean([d for _, d in diffs]) * 100
            print(f"{g:15s} {len(diffs):5d} {100*np.mean(base):9.1f} {100*np.mean(new):9.1f} "
                  f"{dm:+7.1f} [{lo:+5.1f},{hi:+5.1f}] {100*np.mean(bsr):8.1f} {100*np.mean(sr):8.1f} "
                  f"{100*(np.mean(sr)-np.mean(bsr)):+6.1f} {100*np.mean(frac) if frac else 0:6.0f}")
        errs = [e["planner"]["est_err_m"][-1] for s in seeds for e in by_seed[s].values()
                if e.get("planner", {}).get("est_err_m")]
        if errs:
            print(f"belief: median localisation error at the last step {statistics.median(errs):.1f} m")


if __name__ == "__main__":
    main()
