"""Round 12 (Replica heard): level alpha profiled vs level fixed alpha, episode-paired bootstrap (2000 resamples, rng 0), pooled
over seeds by resampling episodes within each seed; also per-scene means. Usage: python3 compare-r12.py [valT|testT]"""
import json, sys, collections
import numpy as np
from pathlib import Path
D = Path(__file__).resolve().parent
sp = sys.argv[1] if len(sys.argv) > 1 else "valT"
base_root, new_root = (D / "valtelr11-ea2b07b", D / "valtelr12-6fa59c3") if sp == "valT" else \
                      (D / "testtelr11-ea2b07b", D / "testtelr12-6fa59c3")
def load(p):
    f = p / sp / "metrics.json"
    if not f.is_file(): return None
    d = json.load(open(f)); return {(e["scene"], e["episode"], e["sound"]): e for e in d["episodes"]}
rng = np.random.default_rng(0); diffs = []; scene = collections.defaultdict(lambda: [[], []])
for s in (101, 202, 303):
    b, n = load(base_root / f"traux1-{s}-edge4-lev"), load(new_root / f"traux1-{s}-edge4-leva")
    if b is None or n is None: print(s, "missing"); continue
    assert set(b) == set(n), "episode sets differ"
    k = sorted(b); d = np.array([n[x]['spl'] - b[x]['spl'] for x in k]); diffs.append(d)
    print(f"seed {s}: lev {100*np.mean([b[x]['spl'] for x in k]):.1f} leva {100*np.mean([n[x]['spl'] for x in k]):.1f}"
          f" SR {100*np.mean([n[x]['success'] for x in k]):.1f} SNA {100*np.mean([b[x]['sna'] for x in k]):.1f}->{100*np.mean([n[x]['sna'] for x in k]):.1f} diff {100*d.mean():+.2f}")
    for x in k: scene[x[0]][0].append(b[x]['spl']); scene[x[0]][1].append(n[x]['spl'])
if diffs:
    boot = np.mean([[d[rng.integers(0, len(d), len(d))].mean() for d in diffs] for _ in range(2000)], axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"pooled diff {100*np.mean([d.mean() for d in diffs]):+.2f} [{100*lo:+.2f},{100*hi:+.2f}] n_seeds={len(diffs)}"
          f" -> rule {'MET' if lo > 0 else 'NOT met'}")
    for sc, (b, n) in sorted(scene.items()): print(f"  {sc:16s} lev {100*np.mean(b):5.1f} leva {100*np.mean(n):5.1f} (n={len(b)})")
