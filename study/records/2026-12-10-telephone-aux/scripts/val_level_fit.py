"""Descriptive only: does the train-fitted level model hold on val scenes? Within-episode R2 and alpha per scene (val diag run)."""
import json, collections, numpy as np
from pathlib import Path
D = Path(__file__).resolve().parent / "leveldiag-ea2b07b/val-edge4/valT/metrics.json"
acc = collections.defaultdict(lambda: [[], []])
for e in json.load(open(D))["episodes"]:
    t = np.array(e["planner"]["level_trace"], float)
    if len(t) < 3: continue
    ld = np.log10(np.maximum(t[:, 3], 0.5)); L = t[:, 2]
    acc[e["scene"]][0].append(ld - ld.mean()); acc[e["scene"]][1].append(L - L.mean())
for sc, (a, b) in sorted(acc.items()):
    a, b = np.concatenate(a), np.concatenate(b); sl = (a @ b) / (a @ a)
    print(f"VAL {sc:16s} alpha={-sl/20:.3f} R2(own fit)={1-np.sum((b-sl*a)**2)/np.sum(b**2):.3f} R2(train alpha 0.694)={1-np.sum((b+20*0.694*a)**2)/np.sum(b**2):.3f}")
