"""Classify step-level evaluation traces (study/trace_eval.py) into failure modes.

Writes results/traces_summary.json. Categories for an episode that ends without success:
  stopped_wrong       - the agent chose STOP away from the goal
  walk_into_wall      - timeout; one grid cell for the last 100 steps and >=50% of
                        those actions are FORWARD (blocked by an obstacle)
  left_right_flip     - timeout; one grid cell, last 100 actions strictly alternate LEFT/RIGHT
  other_in_place      - timeout; one grid cell for the last 100 steps, any other pattern
  stuck_two_cells     - timeout; the last 100 steps visit exactly 2 cells (back-and-forth)
  wander              - timeout; anything else (moves around without stopping)
Also reports how often the timeout episodes were ever next to the goal (distance 0).
"""

import json
import statistics as st
import sys
from collections import Counter
from pathlib import Path

ROOT = Path("/gpfs/scratch/th3482/projects/soundspaces_avnav/runs/trace-v1")
OUT = Path(__file__).resolve().parent / "results/traces_summary.json"
ACT = {0: "stop", 1: "forward", 2: "left", 3: "right"}


def classify(e):
    if e["success"]:
        return "success"
    if e["steps"] < 500:
        return "stopped_wrong"
    cells = [tuple(c) for c in e["cells"][-101:]]
    acts = e["actions"][-100:]
    if len(set(cells)) == 1:
        if sum(a == 1 for a in acts) >= 50:
            return "walk_into_wall"
        if all(a in (2, 3) for a in acts) and all(x != y for x, y in zip(acts, acts[1:])):
            return "left_right_flip"
        return "other_in_place"
    if len(set(cells)) == 2:
        return "stuck_two_cells"
    return "wander"


def summarize(path):
    eps = json.load(open(path))["episodes"]
    n = len(eps)
    cats = Counter(classify(e) for e in eps)
    timeouts = [e for e in eps if e["steps"] >= 500]
    reached = [e for e in timeouts if min(e["dtg"]) <= 0.2]
    acts = Counter(a for e in timeouts for a in e["actions"][-100:])
    first_stuck = []
    for e in timeouts:
        cells = [tuple(c) for c in e["cells"]]
        for t in range(len(cells) - 50):
            if len(set(cells[t:t + 50])) <= 2:
                first_stuck.append(t)
                break
    return {
        "episodes": n,
        "success": 100 * cats["success"] / n,
        "categories_pct": {k: 100 * v / n for k, v in sorted(cats.items())},
        "timeouts": len(timeouts),
        "timeouts_that_passed_through_goal_pct": 100 * len(reached) / max(1, len(timeouts)),
        "timeout_last100_action_mix_pct": {ACT[k]: 100 * v / max(1, sum(acts.values())) for k, v in sorted(acts.items())},
        "timeout_median_step_first_stuck": st.median(first_stuck) if first_stuck else None,
        "success_median_steps": st.median([e["steps"] for e in eps if e["success"]] or [0]),
    }


def main():
    out = {}
    for d in sorted(ROOT.glob("*-unheard-*-*")):
        if (d / "traces.json").is_file():
            out[d.name] = summarize(d / "traces.json")
    # evaluation-sampling noise: same checkpoint, different evaluation seeds
    seeds = [out[k]["success"] for k in out if k.startswith("baseline-101-unheard-sampled-")]
    if len(seeds) >= 2:
        out["eval_seed_noise_baseline101_unheard_success"] = {"values": seeds, "sd": st.stdev(seeds)}
    spl = []
    for k in sorted(out):
        if k.startswith("baseline-101-unheard-sampled-"):
            eps = json.load(open(ROOT / k / "traces.json"))["episodes"]
            spl.append(100 * sum(e["spl"] for e in eps) / len(eps))
    if len(spl) >= 2:
        out["eval_seed_noise_baseline101_unheard_spl"] = {"values": spl, "sd": st.stdev(spl)}
    OUT.write_text(json.dumps(out, indent=1))
    json.dump(out, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
