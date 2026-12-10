"""Round 5 step A: true-goal val seed 101, edge4 + --edge-strong N 16 vs edge4 (C=4), paired bootstrap (2000, rng 0)."""
import json, numpy as np, os
O="/gpfs/scratch/th3482/projects/soundspaces_avnav/runs/diag-path-v1"
ld=lambda p:{e["episode"]:e for e in json.load(open(p))["episodes"]}
base=ld(f"{O}/edge-true-011745f/true-e4/valT/metrics.json"); k=sorted(base); rng=np.random.default_rng(0)
print(f"C=4 {100*np.mean([base[x]['spl'] for x in k]):.2f}")
sm=f"{O}/edge-strong-e884753-smoke/true-e4s20/valT/metrics.json"
if os.path.exists(sm):
    s=ld(sm); w=ld(f"{O}/edge-true-011745f-smoke/true-e16/valT/metrics.json")
    print("smoke worst16: N20", round(np.mean([v['spl'] for v in s.values()]),3), "C16", round(np.mean([v['spl'] for v in w.values()]),3))
for n in (6,20):
    p=f"{O}/edge-strong-e884753/true-e4s{n}/valT/metrics.json"
    if not os.path.exists(p): print(n,"missing"); continue
    m=ld(p); d=np.array([m[x]["spl"]-base[x]["spl"] for x in k]); b=[d[rng.integers(0,len(d),len(d))].mean() for _ in range(2000)]
    print(f"N={n:2d} {100*np.mean([m[x]['spl'] for x in k]):.2f} SR {100*np.mean([m[x]['success'] for x in k]):.1f} diff {100*d.mean():+.2f} [{100*np.percentile(b,2.5):+.2f},{100*np.percentile(b,97.5):+.2f}] better {np.sum(d>0.05)} worse {np.sum(d<-0.05)}")
