"""RIR direction QC (2026-12-10): for each Replica scene, sample source nodes; for receivers 0.4-2 m away and the 4
rendered headings, compare the sign of the direct-sound ILD (first 5 ms after onset) with the geometric left/right side
of the source (convention fitted on apartment_2 north, open pairs agree 0.99). 'open' = navigation-graph geodesic within
5% of the straight distance. Prints per scene: agreement (all / open) and the source nodes with the worst open agreement.
Usage: python rir_qc.py <replica-v1 root> <out.json> scene..."""
import sys, json, math, pickle, numpy as np, networkx as nx
sys.path.insert(0, __file__.rsplit('/', 1)[0]); from ild_lib import readwav
root, out, scenes = sys.argv[1], sys.argv[2], sys.argv[3:]
res = {}
for scene in scenes:
    G = pickle.load(open(f"{root}/metadata/replica/{scene}/graph.pkl", "rb"))
    P = {}
    for line in open(f"{root}/metadata/replica/{scene}/points.txt"):
        k, x, y, _ = line.split(); P[int(k)] = (float(x), -float(y))
    w = lambda u, v, d: math.hypot(P[u][0]-P[v][0], P[u][1]-P[v][1])
    rng = np.random.default_rng(0); srcs = [int(s) for s in rng.choice(sorted(P), min(40, len(P)), replace=False)]
    per = []; allrows = []
    for s in srcs:
        geo = nx.single_source_dijkstra_path_length(G, s, weight=w) if s in G else {}
        rows = []
        for r in P:
            d = math.hypot(P[s][0]-P[r][0], P[s][1]-P[r][1])
            if not 0.4 < d < 2.0: continue
            los = r in geo and geo[r] <= d * 1.05 + 1e-6
            for a in (0, 90, 180, 270):
                try: wv, sr = readwav(f"{root}/binaural_rirs/replica/{scene}/{a}/{r}_{s}.wav")
                except FileNotFoundError: continue
                if not np.abs(wv).max() > 0: continue
                n = int(0.005 * sr) + np.argmax(np.abs(wv).sum(1) > 1e-4 * np.abs(wv).max())
                e = (wv[:n] ** 2).sum(0) + 1e-20
                t = math.radians(-a + 180); lat = (P[s][0]-P[r][0]) * math.cos(t) - (P[s][1]-P[r][1]) * math.sin(t)
                if abs(lat) > 0.3: rows.append((los, bool(np.sign(lat) == np.sign(math.log10(e[0] / e[1])))))
        if rows:
            R = np.array(rows); o = R[R[:, 0] == 1]
            per.append({"node": s, "x": P[s][0], "z": P[s][1], "n": len(R), "agree": float(R[:, 1].mean()),
                        "n_open": len(o), "agree_open": float(o[:, 1].mean()) if len(o) else None})
            allrows += rows
    R = np.array(allrows); o = R[R[:, 0] == 1]
    res[scene] = {"agree": float(R[:, 1].mean()), "agree_open": float(o[:, 1].mean()), "n": len(R), "n_open": len(o),
                  "bad_sources_open_lt_0.8": sum(1 for p in per if p["agree_open"] is not None and p["n_open"] >= 8 and p["agree_open"] < 0.8),
                  "sources": per}
    worst = sorted((p for p in per if p["agree_open"] is not None and p["n_open"] >= 8), key=lambda p: p["agree_open"])[:4]
    print(f"{scene:16s} agree {res[scene]['agree']:.2f} open {res[scene]['agree_open']:.2f} (n_open {len(o)}) "
          f"bad sources {res[scene]['bad_sources_open_lt_0.8']}/{len(per)} worst: "
          + " ".join(f"({p['x']:.1f},{p['z']:.1f}) {p['agree_open']:.2f}" for p in worst), flush=True)
json.dump(res, open(out, "w"), indent=1)
