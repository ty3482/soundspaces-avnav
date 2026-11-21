"""Project clock time for the full matrix from a completed throughput smoke."""

import argparse
import heapq
import json
import math
from pathlib import Path
from statistics import median

from study.summarize import VARIANTS


def durations(probe, budget):
    times = {}
    for name in VARIANTS:
        run = probe / name
        rows = [json.loads(line) for line in (run / "train.jsonl").read_text().splitlines()]
        ppo = [r for r in rows if r["stage"] == "ppo"]
        typical = median(b["seconds"] - a["seconds"] for a, b in zip(ppo[1:], ppo[2:]))
        validation = json.loads((run / "completed.json").read_text())
        measured = json.loads(next(run.glob("val-*.json")).read_text())
        rollouts = measured.get("evaluation_seconds", validation["validation_seconds"])
        setup = max(0, validation["validation_seconds"] - rollouts)
        # Five validation checkpoints plus heard and unheard test.
        eval_seconds = 7 * setup + (2500 + 2000) * rollouts / measured["summary"]["episodes"]
        times[name] = (1.20 * typical * (budget // 750) + eval_seconds) / 3600
    return times


def schedule(times, cards, queue_hours):
    slots = [queue_hours] * cards
    heapq.heapify(slots)
    for length in sorted(list(times.values()) * 3, reverse=True):
        finish = heapq.heappop(slots) + length
        heapq.heappush(slots, finish)
    return max(slots)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", required=True, type=Path)
    parser.add_argument("--cards", required=True, type=int)
    parser.add_argument("--queue-hours", required=True, type=float)
    parser.add_argument("--available-hours", required=True, type=float)
    args = parser.parse_args()
    forecasts = {}
    for budget in (5_000_000, 3_000_000):
        times = durations(args.probe, budget)
        worst = schedule(times, args.cards, args.queue_hours)
        forecasts[str(budget)] = {
            "per_run_hours": times, "matrix_gpu_hours": 3 * sum(times.values()),
            "elapsed_hours": worst,
        }
    chosen = 5_000_000 if forecasts["5000000"]["elapsed_hours"] <= args.available_hours else 3_000_000
    print(json.dumps({"chosen_steps": chosen, "actual_aligned_steps": math.floor(chosen / 750) * 750,
                      "forecast": forecasts}, indent=2))


if __name__ == "__main__":
    main()
