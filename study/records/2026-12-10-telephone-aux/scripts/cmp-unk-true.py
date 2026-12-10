"""Round 10 step A: true-goal val seed 101, edge4 + unknown cost U vs edge4 (episode-paired bootstrap 2000, rng 0); SPL, SNA, SR, steps."""
import json, numpy as np
from pathlib import Path
D = Path(__file__).resolve().parent
L = lambda p: {(e["scene"], e["episode"]): e for e in json.load(open(p))["episodes"]}
b = L(D / "edge-true-011745f/true-e4/valT/metrics.json")
for R in ("1.0", "2.5", "4"):
    p = D / f"unk-true-4ea6567/true-e4-u{R}/valT/metrics.json"
    if not p.is_file(): print(R, "missing"); continue
    n = L(p); assert set(n) == set(b); k = sorted(b)
    d = np.array([n[x]["spl"] - b[x]["spl"] for x in k]); rng = np.random.default_rng(0)
    boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]; lo, hi = np.percentile(boot, [2.5, 97.5])
    f = lambda m, key: 100 * np.mean([m[x][key] for x in k])
    print(f"U={R}: SPL {f(b,'spl'):.2f} -> {f(n,'spl'):.2f} ({100*d.mean():+.2f} [{100*lo:+.2f},{100*hi:+.2f}])"
          f"  SNA {f(b,'sna'):.1f} -> {f(n,'sna'):.1f}  SR {f(n,'success'):.1f}  steps {np.mean([b[x]['steps'] for x in k]):.0f} -> {np.mean([n[x]['steps'] for x in k]):.0f}"
          f"  better/worse>0.05: {np.mean(d>0.05):.1%}/{np.mean(d<-0.05):.1%}")
