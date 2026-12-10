"""Round 6: each column's current config + --edge-cost 4 vs its control, episode-paired bootstrap (2000, rng 0) pooled over seeds.
Usage: python3 compare-r6.py [val|test]"""
import json, sys, numpy as np
from pathlib import Path
D = Path(__file__).resolve().parent; sp = sys.argv[1] if len(sys.argv) > 1 else "val"
COLS = {"ru": ("raux1", "U", "rep7-522cb28/raux1-{s}-comb", "final-replica2-522cb28/raux1-{s}-comb"),
        "mh": ("taux1", "T", "valtelaux-b58b7ce/taux1-{s}-final", "testtelaux-b58b7ce/taux1-{s}-final"),
        "mu": ("aux1", "U", "final-83a74d4/aux1-{s}-belief", "final-83a74d4/aux1-{s}-belief")}
def load(p):
    return {(e["scene"], e["episode"], e["sound"]): e for e in json.load(open(p))["episodes"]} if p.is_file() else None
for col, (tag, L, vctl, tctl) in COLS.items():
    rng = np.random.default_rng(0); diffs = []; rows = []
    for s in (101, 202, 303):
        b = load(D / (vctl if sp == "val" else tctl).format(s=s) / f"{sp}{L}" / "metrics.json")
        n = load(D / f"{sp}edge-011745f" / f"{tag}-{s}-edge4" / f"{sp}{L}" / "metrics.json")
        if b is None or n is None: rows.append(f"{s}:-"); continue
        assert set(b) == set(n), (col, s, "episode sets differ")
        k = sorted(b); d = np.array([n[x]["spl"] - b[x]["spl"] for x in k]); diffs.append(d)
        rows.append(f"{s}: {100*np.mean([b[x]['spl'] for x in k]):.1f}->{100*np.mean([n[x]['spl'] for x in k]):.1f} (SR {100*np.mean([n[x]['success'] for x in k]):.1f})")
    msg = f"{col} {sp}: " + "  ".join(rows)
    if diffs:
        boot = np.mean([[d[rng.integers(0, len(d), len(d))].mean() for d in diffs] for _ in range(2000)], axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        msg += f"  pooled {100*np.mean([d.mean() for d in diffs]):+.2f} [{100*lo:+.2f},{100*hi:+.2f}] n={len(diffs)} -> {'MET' if lo > 0 and len(diffs) == 3 else 'not met'}"
    print(msg)
