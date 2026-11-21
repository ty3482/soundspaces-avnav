"""Submit exactly one Slurm job per formal configuration and seed."""

import argparse
import fcntl
import json
import math
import os
import subprocess
from pathlib import Path

from study.summarize import SEEDS, VARIANTS


SLURM = Path("/cm/shared/apps/slurm/current/bin")
SCRATCH = Path("/gpfs/scratch/th3482/projects/soundspaces_avnav")


def replace_json(path, values):
    temporary = path.with_suffix(".part")
    temporary.write_text(json.dumps(values, indent=2) + "\n")
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--worktree", required=True, type=Path)
    parser.add_argument("--gpu", required=True, choices=("a100", "l40s"))
    parser.add_argument("--forecast", required=True, type=Path)
    args = parser.parse_args()

    forecast = json.loads(args.forecast.read_text())
    steps = forecast["chosen_steps"]
    times = forecast["forecast"][str(steps)]["per_run_hours"]
    args.runs.mkdir(parents=True, exist_ok=True)
    log_dir = args.runs / "logs"
    log_dir.mkdir(exist_ok=True)
    manifest = args.runs / "campaign.json"
    monitor = args.runs / "monitor-jobs.json"
    worktree = str(args.worktree.resolve())
    run_root = str(args.runs.resolve())
    commit = subprocess.check_output(["git", "-C", worktree, "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output(
        ["git", "-C", worktree, "status", "--porcelain=v1", "--untracked-files=all"], text=True
    ).strip():
        raise ValueError("Expected a clean detached worktree")
    config = {"worktree": worktree, "commit": commit, "steps": steps, "gpu": args.gpu,
              "forecast": forecast}
    for ready in (
        SCRATCH / "data/replica-v1/.READY",
        SCRATCH / "data/observations-habitat017-v1/.READY",
        SCRATCH / "envs/habitat017-pytorch241-v1/.FROZEN",
    ):
        if not ready.is_file():
            raise FileNotFoundError(ready)
    with (args.runs / ".submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        current = json.loads(manifest.read_text()) if manifest.is_file() else {**config, "jobs": {}}
        if any(current[key] != value for key, value in config.items()):
            raise ValueError("Experiment definition differs from the existing campaign")
        jobs = current["jobs"]
        estimated = sorted(VARIANTS, key=lambda name: (-times[name], VARIANTS.index(name)))
        for seed in SEEDS:
            for variant in estimated:
                label = f"{variant}-{seed}"
                if label in jobs:
                    continue
                target = Path(run_root) / label
                if target.exists():
                    raise FileExistsError(target)
                cpus, prefix = (10, "a100") if args.gpu == "a100" else (8, "gl40s")
                limit = max(4, math.ceil(2 * times[variant]))
                partitions = f"{prefix}_short,{prefix}_long" if limit <= 72 else f"{prefix}_long"
                raw_job = subprocess.check_output([
                    str(SLURM / "sbatch"), "--parsable", "--partition", partitions,
                    "--gres", f"gpu:{args.gpu}:1", "--cpus-per-task", str(cpus),
                    "--mem", "12G", "--time", f"{limit * 60}", "--job-name", f"ss-{label}",
                    "--output", str(log_dir.resolve() / f"{label}-%j.log"),
                    f"{worktree}/study/run_job.sh", worktree, str(target), variant, str(seed), str(steps),
                ], text=True).strip()
                job_id = raw_job.split(";", 1)[0]
                jobs[label] = job_id
                replace_json(manifest, current)
                replace_json(monitor, {job: {
                    "label": name, "progress": str(log_dir.resolve() / f"{name}-{job}.log")
                } for name, job in jobs.items()})
                print(f"{label} {job_id}", flush=True)


if __name__ == "__main__":
    main()
