"""Aux-head error per true-distance band and scene: policy-driven (none) vs planner-driven (edge4) trajectories, val seed 101."""
import json, math, collections, numpy as np
from pathlib import Path
D = Path(__file__).resolve().parent / "auxshift-56ded80"
bands = [(0, 1), (1, 3), (3, 6), (6, 100)]
for arm in ("none", "edge4"):
    m = json.load(open(D / f"traux1-101-{arm}/valT/metrics.json"))
    print(arm, "SPL %.1f" % (100 * np.mean([e["spl"] for e in m["episodes"]])))
    acc = collections.defaultdict(lambda: [[], []])
    for e in m["episodes"]:
        for row in e.get("aux", []):
            l, c, s, d, b = row[:5]
            berr = abs((math.atan2(s, c) - b + math.pi) % (2 * math.pi) - math.pi) * 180 / math.pi
            for lo, hi in bands:
                if lo <= d < hi:
                    for key in (("all", lo), (e["scene"], lo)):
                        acc[key][0].append(berr); acc[key][1].append(abs(l - math.log1p(d)))
    for key in sorted(acc, key=lambda k: (k[0] != "all", k)):
        b, l = acc[key]
        print(f"  {key[0]:16s} d>={key[1]:<3d} n={len(b):6d} bearing median {np.median(b):5.1f} deg  |dlog1p| mean {np.mean(l):.3f}")
