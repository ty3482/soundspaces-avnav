"""Mean per-step log p(true source cell) by level sigma (0 = no level term) on the training-scene run; overall and by distance."""
import json, numpy as np
from pathlib import Path
D = Path(__file__).resolve().parent / "levscore-01b770e/trainT/metrics.json"
sig = [0, 3, 4, 5, 6, 8, 10, 13, 16, 20, 30]
rows, far = [], []
for e in json.load(open(D))["episodes"]:
    p = e["planner"]; sc = p.get("level_scores", []); tr = p.get("level_trace", [])
    for i, r in enumerate(sc):
        rows.append(r)
        if i < len(tr) and tr[i][3] >= 6: far.append(r)
for name, a in (("all", rows), ("d>=6m", far)):
    a = np.array(a); m = a.mean(0)
    print(name, f"n={len(a)}", " ".join(f"s{s}:{v:.3f}" for s, v in zip(sig, m)), "-> best sigma", sig[int(np.argmax(m))])
