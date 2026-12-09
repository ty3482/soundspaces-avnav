"""In-training validation split by route type, variant vs control, paired over seeds.

Each run writes val-<steps>.json with per-episode results at fixed fractions of training. Episodes
are joined to the official split by episode id and grouped by geodesic distance and bend
(geodesic / straight-line distance): short (<=20 m), long straight (>20 m, bend <1.3), long
mid, long bent (>20 m, bend >1.8). For every group the script prints the 3-seed mean SPL / SR of
variant and control and the paired difference with a t-interval over seeds (95%).

Example:
  python -m study.val_by_route runs/tel-5m-v2 mp3d_tel_cnnbin_gru2_map_ent02 \
      mp3d_tel_cnnbin_gru2_map_ent02_sw --split val_telephone --index 2
"""

import argparse
import gzip
import json
import math
from pathlib import Path

import numpy as np

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}


def geometry(split, path=None):
    """Route group per episode id; path overrides the MP3D split location (e.g. Replica split files)."""
    path = Path(path) if path else Path("data/datasets/audionav/mp3d/v1") / split / f"{split}.json.gz"
    out = {}
    for e in json.load(gzip.open(path, "rt"))["episodes"]:
        g = e["info"]["geodesic_distance"]
        s, t = e["start_position"], e["goals"][0]["position"]
        bend = g / max(math.hypot(s[0] - t[0], s[2] - t[2]), 1e-6)
        if g <= 20:
            group = "short<=20m"
        elif bend < 1.3:
            group = "long-straight"
        elif bend <= 1.8:
            group = "long-mid"
        else:
            group = "long-bent>1.8"
        out[str(e["episode_id"])] = group
    return out


def run_values(run_dir, index, groups):
    files = sorted(Path(run_dir).glob("val-*.json"))
    if len(files) < index:
        return None, None
    f = files[index - 1]
    per = {}
    for e in json.load(open(f))["episodes"]:
        per.setdefault(groups[e["episode"]], []).append((e["spl"], e["success"]))
        per.setdefault("all", []).append((e["spl"], e["success"]))
    return f.name, {k: np.mean(v, axis=0) * 100 for k, v in per.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root")
    p.add_argument("control")
    p.add_argument("variant")
    p.add_argument("--split", required=True)
    p.add_argument("--index", type=int, required=True, help="k-th validation of the run (1-5)")
    p.add_argument("--seeds", nargs="+", default=["101", "202", "303"])
    a = p.parse_args()
    groups = geometry(a.split)
    counts = {}
    for g in groups.values():
        counts[g] = counts.get(g, 0) + 1
    counts["all"] = len(groups)
    res = {}
    for name in (a.control, a.variant):
        for s in a.seeds:
            fname, v = run_values(Path(a.root) / f"{name}-{s}", a.index, groups)
            if v is not None:
                res[name, s] = v
                print(f"{name}-{s}: {fname}")
    seeds = [s for s in a.seeds if (a.control, s) in res and (a.variant, s) in res]
    print(f"paired seeds: {seeds}  (SPL / SR in %, diff = variant - control, 95% t-interval)")
    for g in ("all", "short<=20m", "long-straight", "long-mid", "long-bent>1.8"):
        c = np.array([res[a.control, s][g] for s in seeds])
        v = np.array([res[a.variant, s][g] for s in seeds])
        d = v - c
        line = f"{g:14s} n={counts.get(g, 0):3d}  control {c[:, 0].mean():5.1f}/{c[:, 1].mean():5.1f}  " \
               f"variant {v[:, 0].mean():5.1f}/{v[:, 1].mean():5.1f}  dSPL {d[:, 0].mean():+5.1f}"
        if len(seeds) > 1:
            half = T95[len(seeds) - 1] * d[:, 0].std(ddof=1) / math.sqrt(len(seeds))
            line += f" [{d[:, 0].mean() - half:+.1f}, {d[:, 0].mean() + half:+.1f}]"
        line += f"  dSR {d[:, 1].mean():+5.1f}"
        print(line)


if __name__ == "__main__":
    main()
