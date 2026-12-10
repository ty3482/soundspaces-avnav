"""Paired comparison of tel-aux val_telephone arms vs the incumbent (valtel-b58b7ce), per seed and pooled.
Episode-paired bootstrap (2000 resamples, rng seed 0) of the mean SPL difference, pooled over seeds by
resampling episodes within each seed. Usage: python3 compare-telaux.py <mp3d|replica> [split dir name valT|testT]"""
import json, sys
import numpy as np
from pathlib import Path

D = Path(__file__).resolve().parent
ds = sys.argv[1]; sp = sys.argv[2] if len(sys.argv) > 2 else "valT"
if sp == "valT":
    inc_root, new_root = D / "valtel-b58b7ce", D / "valtelaux-b58b7ce"
    inc = {"mp3d": "aux1-{s}-final", "replica": "raux1-{s}-final"}[ds]
else:
    inc_root, new_root = D / "final-tel", D / "testtelaux-b58b7ce"
    inc = {"mp3d": "aux1-{s}-final", "replica": "raux1-{s}-final"}[ds]
tag = {"mp3d": "taux1", "replica": "traux1"}[ds]
arms = {"mp3d": ["none", "final"], "replica": ["none", "b1", "comb"]}[ds]
seeds = [101, 202, 303]

def load(p):
    f = p / sp / "metrics.json"
    if not f.is_file(): return None
    d = json.load(open(f))
    return {(e["scene"], e["episode"], e["sound"]): e["spl"] for e in d["episodes"]}, d["summary"]

base = {s: load(inc_root / inc.format(s=s)) for s in seeds}
print(f"{ds} {sp}  incumbent: " + " ".join(f"{100*b[1]['spl']:.1f}" if b else "-" for b in base.values()))
rng = np.random.default_rng(0)
for a in arms:
    rows, diffs = [], []
    for s in seeds:
        n = load(new_root / f"{tag}-{s}-{a}")
        if n is None or base[s] is None: rows.append("-"); continue
        k = sorted(base[s][0]); assert set(k) == set(n[0]), "episode sets differ"
        diffs.append(np.array([n[0][x] - base[s][0][x] for x in k]))
        rows.append(f"{100*n[1]['spl']:.1f}")
    msg = f"  {a:5s}: " + " ".join(rows)
    if diffs:
        means = [d.mean() for d in diffs]
        boot = np.mean([[d[rng.integers(0, len(d), len(d))].mean() for d in diffs] for _ in range(2000)], axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        msg += f"  mean {100*np.mean([float(np.mean(list(load(new_root/f'{tag}-{s}-{a}')[0].values()))) for s in seeds if load(new_root/f'{tag}-{s}-{a}')]):.1f}"
        msg += f"  diff vs incumbent {100*np.mean(means):+.2f} [{100*lo:+.2f},{100*hi:+.2f}] (n_seeds={len(diffs)})"
    print(msg)
