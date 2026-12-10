"""Goal-head bearing error vs the straight-line source direction and vs the true path direction (2 m / 4 m ahead), per scene and
true-distance band; val seed 101, round-11 config. Gate: apartment_2, d >= 6 m, med err(path4) <= 0.6 x med err(straight)."""
import json, math, collections, numpy as np
from pathlib import Path
D = Path(__file__).resolve().parent / "pathalign-cb758ad/valT/metrics.json"
ang = lambda a: abs((a + math.pi) % (2 * math.pi) - math.pi) * 180 / math.pi
acc = collections.defaultdict(lambda: [[], [], []])
for e in json.load(open(D))["episodes"]:
    aux, lev, wp = e.get("aux", []), e["planner"].get("level_trace", []), e["planner"].get("path_waypoints", [])
    for row, lt, w in zip(aux, lev, wp):
        l, c, s, rho, phi = row[:5]
        x, z, _, d, h = lt
        pred = math.radians(h) - math.atan2(s, c)
        true = math.radians(h) - phi
        p2 = math.atan2(w[1] - z, w[0] - x); p4 = math.atan2(w[3] - z, w[2] - x)
        band = "d<3" if d < 3 else ("3-6" if d < 6 else ">=6")
        for key in ((e["scene"], band), ("all", band)):
            acc[key][0].append(ang(pred - true)); acc[key][1].append(ang(pred - p2)); acc[key][2].append(ang(pred - p4))
for k in sorted(acc):
    a, b, c = (np.median(v) for v in acc[k])
    print(f"{k[0]:16s} {k[1]:4s} n={len(acc[k][0]):5d}  straight {a:5.1f}  path2m {b:5.1f}  path4m {c:5.1f}  ratio4 {c/a:.2f}")
a, _, c = (np.median(v) for v in acc[("apartment_2", ">=6")])
print("GATE apartment_2 d>=6:", "MET" if c <= 0.6 * a else "NOT met", f"({c:.1f} vs {a:.1f})")
