"""Localisation accuracy of the aux goal head along evaluation trajectories (decision gate for a
localise-then-plan agent, TASK_STATE 2026-12-09).

Input: metrics.json written by `study.evaluate --aux-diag` (per step: head output
[log1p d, cos b, sin b] and the true polar goal [d, b] of the POINTGOAL sensor, straight-line).
Output: per true-distance bin and per route group (study.val_by_route.geometry, MP3D splits):
number of steps, median / 75th-percentile bearing error (degrees), share of steps with bearing
error < 30 and < 45 degrees, median distance error (m) and median relative distance error.

Usage: python3 study/aux_diag.py <metrics.json> [--split val_multiple_unheard]
"""

import argparse
import json
import math

import numpy as np

from study.val_by_route import geometry

BINS = [(0, 3), (3, 6), (6, 10), (10, 15), (15, 20), (20, 30), (30, 1e9)]


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def summary(rows):
    if not rows:
        return None
    a = np.array(rows)
    bearing_err = np.degrees(np.abs(a[:, 0]))
    dist_err = np.abs(a[:, 1] - a[:, 2])
    rel = dist_err / np.maximum(a[:, 2], 0.5)
    return {"steps": len(a), "bearing_med": float(np.median(bearing_err)),
            "bearing_p75": float(np.percentile(bearing_err, 75)),
            "within30": float(np.mean(bearing_err < 30)), "within45": float(np.mean(bearing_err < 45)),
            "dist_med": float(np.median(dist_err)), "rel_med": float(np.median(rel))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("metrics")
    p.add_argument("--split", default="val_multiple_unheard")
    a = p.parse_args()
    groups = geometry(a.split)
    by_bin, by_group, failed_last = {}, {}, []
    for e in json.load(open(a.metrics))["episodes"]:
        group = groups[e["episode"]]
        for k, (logd, c, s, d, b) in enumerate(e["aux"]):
            row = (wrap(math.atan2(s, c) - b), math.expm1(logd), d)
            for lo, hi in BINS:
                if lo <= d < hi:
                    by_bin.setdefault(f"{lo}-{hi if hi < 1e8 else 'inf'} m", []).append(row)
            by_group.setdefault(group, []).append(row)
            by_group.setdefault("all", []).append(row)
        if not e["success"] and e["aux"]:
            logd, c, s, d, b = e["aux"][-1]
            failed_last.append((wrap(math.atan2(s, c) - b), math.expm1(logd), d))
    out = {"by_true_distance": {k: summary(v) for k, v in by_bin.items()},
           "by_route": {k: summary(v) for k, v in by_group.items()},
           "failed_episodes_last_step": summary(failed_last)}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
