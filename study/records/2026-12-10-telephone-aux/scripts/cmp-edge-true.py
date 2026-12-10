"""Round 4 step A: true-goal val (seed 101) with --edge-cost C vs C=0 (diagtel-b58b7ce/traux1-101-true), paired
episode bootstrap (2000, rng 0), per scene; also truegr ceiling."""
import json, collections, numpy as np
S="/gpfs/scratch/th3482/projects/soundspaces_avnav/runs"
ld=lambda p:{e["episode"]:e for e in json.load(open(p))["episodes"]}
base=ld(f"{S}/diag-loc-v1/diagtel-b58b7ce/traux1-101-true/valT/metrics.json"); gr=ld(f"{S}/diag-loc-v1/diagtel-b58b7ce/traux1-101-truegr/valT/metrics.json")
k=sorted(base); rng=np.random.default_rng(0)
print(f"C=0 {100*np.mean([base[x]['spl'] for x in k]):.1f}  truegr {100*np.mean([gr[x]['spl'] for x in k]):.1f}")
for c in (4,16,64):
    try: n=ld(f"{S}/diag-path-v1/edge-true-011745f/true-e{c}/valT/metrics.json")
    except FileNotFoundError: print(c,"missing"); continue
    d=np.array([n[x]["spl"]-base[x]["spl"] for x in k]); b=[d[rng.integers(0,len(d),len(d))].mean() for _ in range(2000)]
    sc=collections.defaultdict(list)
    for x in k: sc[base[x]["scene"]].append(n[x]["spl"]-base[x]["spl"])
    print(f"C={c:3d} {100*np.mean([n[x]['spl'] for x in k]):.1f} SR {100*np.mean([n[x]['success'] for x in k]):.1f} diff {100*d.mean():+.2f} [{100*np.percentile(b,2.5):+.2f},{100*np.percentile(b,97.5):+.2f}] worse>0.05 {np.mean(d<-0.05):.3f} better>0.05 {np.mean(d>0.05):.3f} | "+" ".join(f"{s[:8]} {100*np.mean(v):+.1f}" for s,v in sorted(sc.items())))
