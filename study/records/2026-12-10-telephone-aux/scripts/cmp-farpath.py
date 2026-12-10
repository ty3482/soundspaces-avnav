"""Far-path simulation vs the round-11 config, val seed 101, episode-paired bootstrap (2000, rng 0); per scene."""
import json, collections, numpy as np
from pathlib import Path
D = Path(__file__).resolve().parent
L = lambda p: {(e["scene"], e["episode"]): e for e in json.load(open(p))["episodes"]}
b = L(D / "valtelr11-ea2b07b/traux1-101-edge4-lev/valT/metrics.json")
for N in (45, 0):
    p = D / f"farpath-c8844d9/traux1-101-far{N}/valT/metrics.json"
    if not p.is_file(): print(N, "missing"); continue
    n = L(p); k = sorted(b); d = np.array([n[x]["spl"] - b[x]["spl"] for x in k]); rng = np.random.default_rng(0)
    lo, hi = np.percentile([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)], [2.5, 97.5])
    sim = np.mean([n[x]["planner"].get("far_path_sim_steps", 0) for x in k])
    print(f"N={N}: {100*np.mean([b[x]['spl'] for x in k]):.2f} -> {100*np.mean([n[x]['spl'] for x in k]):.2f} ({100*d.mean():+.2f} [{100*lo:+.2f},{100*hi:+.2f}]) SR {100*np.mean([n[x]['success'] for x in k]):.1f} sim steps/ep {sim:.1f}")
    sc = collections.defaultdict(list)
    for x, v in zip(k, d): sc[x[0]].append(v)
    print("   ", " ".join(f"{s}:{100*np.mean(v):+.1f}(n={len(v)})" for s, v in sorted(sc.items())))
