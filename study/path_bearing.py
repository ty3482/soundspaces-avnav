"""Diagnostic: does the aux head's bearing follow the straight line to the source or the sound
propagation path (direction to a point k metres along the geodesic on the scene graph)?

Input: an evaluate.py metrics.json written with --trace and --planner/--aux-diag (per-step agent
cell [x, z] and aux [pred log1p d, cos, sin, true d, true phi]), the split file (goal positions)
and the SoundSpaces scene graphs (data/replica-v1/metadata/<dataset>/<scene>/graph.pkl).
Convention (study.localise.goal_world): world angle a = radians(heading) - phi, a = atan2(dz, dx).
Usage: python -m study.path_bearing <metrics.json> <split.json.gz> <metadata dir>"""
import gzip, json, math, pickle, sys
from collections import defaultdict

import networkx as nx
import numpy as np


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def main(metrics, split, metadata):
    goals = {}
    for e in json.load(gzip.open(split))["episodes"]:
        goals[(e["scene_id"].split("/")[-3] if e["scene_id"].count("/") >= 2 else e["scene_id"], str(e["episode_id"]))] = e["goals"][0]["position"]
    graphs, stats = {}, defaultdict(lambda: defaultdict(list))
    for ep in json.load(open(metrics))["episodes"]:
        scene = ep["scene"]
        if scene not in graphs:
            g = pickle.load(open(f"{metadata}/{scene}/graph.pkl", "rb"))
            ids = list(g.nodes)
            pts = np.array([[g.nodes[n]["point"][0], g.nodes[n]["point"][2]] for n in ids])
            graphs[scene] = (g, ids, pts, {})
        g, ids, pts, cache = graphs[scene]
        gx, _, gz = goals[(scene, ep["episode"])]
        gnode = ids[int(np.argmin(((pts - [gx, gz]) ** 2).sum(1)))]
        if gnode not in cache:
            cache[gnode] = nx.single_source_shortest_path(g, gnode)  # paths from goal; reverse for agent->goal
        paths = cache[gnode]
        for (x, z), a in zip(ep["cells"], ep["aux"]):
            pl, c, s, d, phi = a
            if d < 0.75:
                continue
            a_true = math.atan2(gz - z, gx - x)
            a_pred = wrap(a_true + phi - math.atan2(s, c))
            node = ids[int(np.argmin(((pts - [x, z]) ** 2).sum(1)))]
            if node not in paths:
                continue
            path = list(reversed(paths[node]))  # agent node -> goal node
            band = "<3" if d < 3 else "3-6" if d < 6 else ">6"
            row = stats[(scene, band)]
            row["euclid"].append(abs(wrap(a_pred - a_true)))
            for k in (2, 4, 8):
                p = pts[ids.index(path[min(k, len(path) - 1)])]
                if math.hypot(p[0] - x, p[1] - z) < 1e-6:
                    p = (gx, gz)
                row[f"path{k * 0.5:g}m"].append(abs(wrap(a_pred - math.atan2(p[1] - z, p[0] - x))))
            row["geo_over_euclid"].append((len(path) - 1) * 0.5 / max(d, 1e-6))
    for key in sorted(stats):
        row = stats[key]
        cols = " ".join(f"{k} {np.degrees(np.median(v)):5.1f}" for k, v in row.items() if k != "geo_over_euclid")
        print(f"{key[0]:16s} d{key[1]:4s} n{len(row['euclid']):6d} median |pred - target| deg: {cols} | geodesic/euclid {np.median(row['geo_over_euclid']):.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
