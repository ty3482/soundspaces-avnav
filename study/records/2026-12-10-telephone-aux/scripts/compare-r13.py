"""Round 13: level sigma 4 / 6 vs the round-11 config (sigma 9.71). Fixed split: half A = sha256(f"{scene}|{episode}") even.
Step 1 (half A only): pick the sigma with the larger pooled mean diff, only if that diff > 0. Step 2 (half B): episode-paired
bootstrap (2000, rng 0) pooled over seeds; rule = lower bound > 0. Usage: python3 compare-r13.py [valT|testT] [sigma for test]."""
import json, sys, hashlib, numpy as np
from pathlib import Path
D = Path(__file__).resolve().parent
sp = sys.argv[1] if len(sys.argv) > 1 else "valT"
base_root = D / ("valtelr11-ea2b07b" if sp == "valT" else "testtelr11-ea2b07b")
new_root = D / ("valtelr13-ea2b07b" if sp == "valT" else "testtelr13-ea2b07b")
half = lambda k: int(hashlib.sha256(f"{k[0]}|{k[1]}".encode()).hexdigest(), 16) % 2  # 0 = A, 1 = B
def load(p):
    f = p / sp / "metrics.json"
    return {(e["scene"], e["episode"]): e for e in json.load(open(f))["episodes"]} if f.is_file() else None
def boot(diffs, rng):
    b = np.mean([[d[rng.integers(0, len(d), len(d))].mean() for d in diffs] for _ in range(2000)], axis=1)
    return np.percentile(b, [2.5, 97.5])
def diffs_for(sg, which):
    out = []
    for s in (101, 202, 303):
        b, n = load(base_root / f"traux1-{s}-edge4-lev"), load(new_root / f"traux1-{s}-edge4-lev-s{sg}")
        if b is None or n is None: return None
        k = sorted(x for x in b if which is None or half(x) == which)
        out.append(np.array([n[x]["spl"] - b[x]["spl"] for x in k]))
    return out
if sp == "valT":
    res = {}
    for sg in (4, 6):
        d = diffs_for(sg, 0)
        if d is None: print(sg, "missing"); continue
        lo, hi = boot(d, np.random.default_rng(0)); res[sg] = np.mean([x.mean() for x in d])
        print(f"half A (n={sum(map(len, d))}): sigma {sg}: {100*res[sg]:+.2f} [{100*lo:+.2f},{100*hi:+.2f}]")
    if not res: sys.exit()
    sg = max(res, key=res.get)
    if res[sg] <= 0: print("no sigma better than 9.71 on half A -> stop"); sys.exit()
    d = diffs_for(sg, 1); lo, hi = boot(d, np.random.default_rng(0))
    print(f"half B (n={sum(map(len, d))}): sigma {sg}: {100*np.mean([x.mean() for x in d]):+.2f} [{100*lo:+.2f},{100*hi:+.2f}] -> rule {'MET' if lo > 0 else 'NOT met'}")
    d = diffs_for(sg, None); lo, hi = boot(d, np.random.default_rng(0))
    print(f"full val (descriptive): sigma {sg}: {100*np.mean([x.mean() for x in d]):+.2f} [{100*lo:+.2f},{100*hi:+.2f}]")
else:
    sg = int(sys.argv[2]); d = diffs_for(sg, None); lo, hi = boot(d, np.random.default_rng(0))
    print(f"TEST sigma {sg} vs 9.71: {100*np.mean([x.mean() for x in d]):+.2f} [{100*lo:+.2f},{100*hi:+.2f}]")
