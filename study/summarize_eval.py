"""Summarise a comparison group evaluated with study/eval_split.sh (temperature chosen on
validation): test SPL heard/unheard per config, paired difference vs a control (95% paired
t-interval over seeds), and a failure decomposition by geodesic distance and by path bend
(geodesic / euclidean start-goal distance) from the paired test splits.

Usage: python3 study/summarize_eval.py <results-dir> <control> <config>... [--seeds 101 202 303]
       [--splits splits/LATEST] [--json out.json]
"""

import argparse
import glob
import gzip
import json
import math
import statistics as st
from pathlib import Path

T_CRIT = {2: 4.303, 3: 3.182, 4: 2.776}  # two-sided 95% t quantiles by degrees of freedom


def selected_temperature(results, config, seed):
    found = sorted(glob.glob(f"{results}/{config}-{seed}/best/testH-T*"))
    if not found:
        return None
    return found[0].split("testH-T")[1]


def episodes(results, config, seed, split, temp):
    path = Path(results) / f"{config}-{seed}" / "best" / f"test{split}-T{temp}" / "metrics.json"
    return json.loads(path.read_text())["episodes"] if path.exists() else None


def geometry(splits):
    out = {}
    for label, split in (("H", "heard"), ("U", "unheard")):
        with gzip.open(Path(splits) / f"test_paired_{split}.json.gz", "rt") as stream:
            for e in json.load(stream)["episodes"]:
                a, b = e["start_position"], e["goals"][0]["position"]
                euclid = math.hypot(a[0] - b[0], a[2] - b[2])
                geo = e["info"]["geodesic_distance"]
                out[(label, str(e["episode_id"]))] = (geo, geo / max(euclid, 0.25))
    return out


def paired(a, b):
    d = [x - y for x, y in zip(a, b)]
    m = st.mean(d)
    if len(d) < 2:
        return m, float("nan"), False
    half = T_CRIT.get(len(d) - 1, 2.0) * st.stdev(d) / math.sqrt(len(d))
    return m, half, abs(m) > half


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results")
    p.add_argument("control")
    p.add_argument("configs", nargs="+")
    p.add_argument("--seeds", nargs="+", default=["101", "202", "303"])
    p.add_argument("--splits", default="splits/LATEST")
    p.add_argument("--json")
    args = p.parse_args()
    geo = geometry(args.splits)
    report = {}
    for config in [args.control] + args.configs:
        row = {"temperature": {}, "spl": {}, "fail": {}, "far_fail": {}, "bent_spl": {}}
        complete = True
        for split in "HU":
            spl, fail, far, bent = [], [], [], []
            for seed in args.seeds:
                temp = selected_temperature(args.results, config, seed)
                eps = episodes(args.results, config, seed, split, temp) if temp else None
                if eps is None:
                    complete = False
                    break
                row["temperature"][seed] = temp
                n = len(eps)
                spl.append(100 * st.mean(e["spl"] for e in eps))
                fail.append(100 * sum(e["success"] == 0 for e in eps) / n)
                far.append(100 * sum(e["success"] == 0 and e["distance_to_goal"] > 1.5 for e in eps) / n)
                b = [e for e in eps if geo[(split, e["episode"])][1] > 1.6]
                bent.append(100 * st.mean(e["spl"] for e in b))
            if not complete:
                break
            row["spl"][split], row["fail"][split] = spl, fail
            row["far_fail"][split], row["bent_spl"][split] = far, bent
        row["complete"] = complete
        report[config] = row
    ctrl = report[args.control]
    print(f"control {args.control}; paired diffs with 95% t-interval over seeds {args.seeds}")
    for config, row in report.items():
        if not row["complete"]:
            print(f"{config:22s} incomplete")
            continue
        cells = []
        for split in "HU":
            m = st.mean(row["spl"][split])
            extra = f"fail {st.mean(row['fail'][split]):4.1f} far {st.mean(row['far_fail'][split]):4.1f} bentSPL {st.mean(row['bent_spl'][split]):4.1f}"
            if config != args.control and ctrl["complete"]:
                d, h, sig = paired(row["spl"][split], ctrl["spl"][split])
                cells.append(f"{split} {m:5.1f} ({d:+5.1f}±{h:4.1f}{'*' if sig else ' '}) {extra}")
            else:
                cells.append(f"{split} {m:5.1f}                {extra}")
        temps = sorted(set(row["temperature"].values()))
        print(f"{config:22s} T={','.join(temps):4s} | " + " | ".join(cells))
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
