"""Source-location prior from TRAINING episodes only (train_telephone, same-floor): histogram of the start-source Euclidean
distance (0.5 m bins, 0-16 m), converted to a per-area log density log(f(r) / (2 pi r)) (r floored at 0.25 m), with a floor of
1e-4 of the max bin for empty bins. Output: distance_prior_train.json {edges, log_area_density}."""
import gzip, json, glob, numpy as np
src = "/gpfs/scratch/th3482/projects/soundspaces_avnav/data/replica-v1/datasets/audionav/replica/v1/train_telephone/content"
d = []
for f in sorted(glob.glob(src + "/*.json.gz")):
    for e in json.load(gzip.open(f))["episodes"]:
        s, g = np.array(e["start_position"]), np.array(e["goals"][0]["position"])
        if abs(s[1] - g[1]) <= 0.5:
            d.append(np.hypot(*(s - g)[[0, 2]]))
edges = np.arange(0, 16.01, 0.5); h, _ = np.histogram(d, bins=edges)
pdf = h / h.sum() / 0.5
pdf = np.maximum(pdf, 1e-4 * pdf.max())
mid = np.maximum((edges[:-1] + edges[1:]) / 2, 0.25)
lad = np.log(pdf / (2 * np.pi * mid))
json.dump({"edges": edges.tolist(), "log_area_density": lad.tolist(), "n": len(d)}, open("distance_prior_train.json", "w"), indent=1)
print(len(d), np.round(lad - lad.max(), 2).tolist())
