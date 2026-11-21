"""Aggregate completed runs by training seed and keep test splits paired."""

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


VARIANTS = ("baseline", "vision", "audio", "memory", "training", "combined")
METRICS = ("success", "spl", "sna", "distance_to_goal")
TESTS = ("heard", "unheard")
SEEDS = (101, 202, 303)


def load_accounting(path):
    jobs = {}
    with path.open() as stream:
        for job, elapsed, resources, *_ in csv.reader(stream, delimiter="|"):
            match = re.search(r"(?:^|,)gres/gpu=(\d+)(?:,|$)", resources)
            if match and elapsed.isdigit():
                jobs[job] = int(elapsed) * int(match.group(1)) / 3600
    return jobs


def mean_std(samples):
    return {"mean": mean(samples), "sd": stdev(samples) if len(samples) > 1 else None}


def aggregate(root, jobs):
    by_split = defaultdict(dict)
    budgets = set()
    gpu_hours = defaultdict(dict)
    missing = []
    for variant in VARIANTS:
        for seed in SEEDS:
            run = root / f"{variant}-{seed}"
            if not (run / ".COMPLETE").is_file():
                missing.append(f"{variant}-{seed}")
                continue
            recipe = json.loads((run / "recipe.json").read_text())
            if recipe["variant"] != variant or recipe["seed"] != seed or recipe["smoke"]:
                raise ValueError(f"Unexpected experiment definition in {run}")
            budgets.add(recipe["steps"])
            segments = (run / "slurm-segments.tsv").read_text().splitlines()
            gpu_hours[variant][seed] = sum(jobs[row.split("\t")[0]] for row in segments)
            paired = []
            for split in TESTS:
                metrics = json.loads((run / f"test-{split}/metrics.json").read_text())
                keys = {(row["scene"], str(row["episode"])) for row in metrics["episodes"]}
                if len(keys) != 1000:
                    raise ValueError(f"Incomplete {split} evaluation in {run}")
                paired.append(keys)
                by_split[(variant, split)][seed] = metrics["summary"]
            if paired[0] != paired[1]:
                raise ValueError(f"Unpaired test episodes in {run}")
    if len(budgets) > 1:
        raise ValueError(f"Different budgets in one formal matrix: {sorted(budgets)}")

    table = []
    interaction = {}
    for split in TESTS:
        baseline = by_split[("baseline", split)]
        for variant in VARIANTS:
            rows = by_split[(variant, split)]
            matched = rows.keys() & baseline.keys()
            differences = {seed: rows[seed]["spl"] - baseline[seed]["spl"]
                           for seed in sorted(matched)}
            table.append({
                "variant": variant, "split": split, "seeds": sorted(rows),
                "metrics": {k: mean_std([row[k] for row in rows.values()]) for k in METRICS}
                if rows else {},
                "spl_delta": mean_std(list(differences.values())) if differences else None,
                "spl_delta_by_seed": differences,
                "allocated_gpu_hours_by_seed": gpu_hours[variant],
            })
        common = set(SEEDS).intersection(*(by_split[(name, split)] for name in VARIANTS))
        if common:
            residual = {}
            for seed in sorted(common):
                base = baseline[seed]["spl"]
                individual = sum(by_split[(name, split)][seed]["spl"] - base for name in VARIANTS[1:-1])
                residual[seed] = by_split[("combined", split)][seed]["spl"] - base - individual
            interaction[split] = {"mean_sd": mean_std(list(residual.values())), "by_seed": residual}
    return {
        "budget": next(iter(budgets), None), "missing_runs": missing, "table": table,
        "combined_minus_sum_of_deltas": interaction,
        "allocated_gpu_hours": sum(sum(rows.values()) for rows in gpu_hours.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--accounting", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    summary = aggregate(args.runs, load_accounting(args.accounting))
    if summary["missing_runs"] and not args.partial:
        raise RuntimeError(f"Unfinished runs: {summary['missing_runs']}")
    args.out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
