"""Aggregate completed runs by training seed and keep test splits paired."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


VARIANTS = ("baseline", "vision", "audio", "memory", "training", "combined")
METRICS = ("success", "spl", "sna", "distance_to_goal")
TESTS = ("heard", "unheard")
SEEDS = (101, 202, 303)
DEFAULT_SPLITS = Path(__file__).resolve().parents[1] / "splits" / "LATEST"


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


def expected_episodes(splits):
    manifest = json.loads((splits / "manifest.json").read_text())
    expected = {}
    geometry = {}
    for split in TESTS:
        entry = manifest["tests"][split]
        path = splits / entry["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Split payload differs from the manifest: {path}")
        with gzip.open(path, "rt") as stream:
            episodes = json.load(stream)["episodes"]
        keys = {(Path(row["scene_id"]).parts[-3], str(row["episode_id"]),
                 row["info"]["sound"]) for row in episodes}
        if len(keys) != len(episodes) or len(keys) != entry["episodes"] or len(keys) != 1000:
            raise ValueError(f"Invalid episode assignments in {path}")
        expected[split] = keys
        geometry[split] = {(row["scene_id"], row["episode_id"]): row for row in episodes}
        for row in episodes:
            del row["info"]["sound"]
        if len(geometry[split]) != len(episodes):
            raise ValueError(f"Duplicate episode geometry in {path}")
    if geometry["heard"] != geometry["unheard"]:
        raise ValueError("Fixed heard and unheard tests have different episode geometry")
    return expected


def verify_evaluation(path, expected):
    metrics = json.loads(path.read_text())
    episodes = metrics["episodes"]
    keys = {(row["scene"], str(row["episode"]), row["sound"]) for row in episodes}
    if keys != expected or len(episodes) != len(expected):
        raise ValueError(f"Episode or sound assignments differ from the declared test: {path}")
    summary = metrics["summary"]
    if summary["episodes"] != len(expected) or not all(math.isfinite(x) for x in summary.values()):
        raise ValueError(f"Invalid evaluation summary: {path}")
    for metric in METRICS:
        observations = [row[metric] for row in episodes]
        maximum = math.inf if metric == "distance_to_goal" else 1.0
        if not all(math.isfinite(value) and 0 <= value <= maximum for value in observations):
            raise ValueError(f"Out-of-range {metric} in {path}")
        if not math.isclose(mean(observations), summary[metric], rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(f"Aggregated {metric} differs from per-episode values: {path}")
    return summary


def aggregate(root, jobs, splits=DEFAULT_SPLITS):
    expected = expected_episodes(splits)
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
            for split in TESTS:
                path = run / f"test-{split}/metrics.json"
                by_split[(variant, split)][seed] = verify_evaluation(path, expected[split])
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
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    summary = aggregate(args.runs, load_accounting(args.accounting), splits=args.splits)
    if summary["missing_runs"] and not args.partial:
        raise RuntimeError(f"Unfinished runs: {summary['missing_runs']}")
    args.out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
