"""Archive compact per-run reproduction records in the home project."""

import argparse
import hashlib
import io
import json
import os
import shutil
import tarfile
from collections import defaultdict
from pathlib import Path


SCRATCH = Path("/gpfs/scratch/th3482/projects/soundspaces_avnav")


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def add_json(archive, name, data):
    payload = json.dumps(data, allow_nan=False, indent=2).encode() + b"\n"
    info = tarfile.TarInfo(name)
    info.size = len(payload)
    archive.addfile(info, io.BytesIO(payload))


def run_record(source, output, job_accounting):
    recipe = json.loads((source / "recipe.json").read_text())
    updates = defaultdict(list)
    with (source / "train.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            updates[str(row.get("segment"))].append(row["steps"])
    segments = []
    for job, node, partition in (line.split("\t") for line in
                                 (source / "slurm-segments.tsv").read_text().splitlines()):
        steps = updates[job]
        segments.append({
            "job": job, "node": node, "partition": partition,
            "first_logged_step": min(steps) if steps else None,
            "last_logged_step": max(steps) if steps else None,
            "allocated_seconds": job_accounting[job][0],
            "allocated_resources": job_accounting[job][1],
        })
    weights = {}
    for filename in ("best.pth", "last.pth"):
        path = source / filename
        weights[filename] = {"file": str(path), "sha256": file_hash(path)}
    evaluations = {}
    for report in [*sorted(source.glob("val-*.json")), *sorted(source.glob("test-*/metrics.json"))]:
        evaluations[str(report.relative_to(source))] = json.loads(report.read_text())["summary"]
    commit, tree = (source / "git-revision.txt").read_text().splitlines()
    temporary = output.with_suffix(".part")
    with tarfile.open(temporary, "w:gz", compresslevel=6) as archive:
        add_json(archive, "run.json", {
            "run_dir": str(source), "commit": commit, "tree": tree,
            "variant": recipe["variant"], "seed": recipe["seed"], "segments": segments,
            "weights": weights, "environment_manifests": "shared-environment/",
            "held_out_results": {
                key: values for key, values in evaluations.items() if key.startswith("test-")
            },
        })
        add_json(archive, "validation-and-tests.json", evaluations)
        for name in ("recipe.json", "assets.sha256", "source.sha256", "train.jsonl",
                     "batch-script.sh", "device.txt", "completed.json"):
            archive.add(source / name, arcname=name)
        for command in sorted(source.glob("command-*.txt")):
            archive.add(command, arcname=command.name)
    os.replace(temporary, output)


def shared_inputs(destination):
    env = SCRATCH / "envs/habitat017-pytorch241-v1"
    target = destination / "shared-environment"
    target.mkdir(exist_ok=True)
    for path in (
        env / "conda-explicit.txt",
        env / "pip-freeze.txt",
        SCRATCH / "data/replica-v1/downloads.sha256",
        SCRATCH / "data/observations-habitat017-v1/observations.sha256",
        SCRATCH / "data/observations-habitat017-v1/egl-runtime.sha256",
    ):
        shutil.copyfile(path, target / path.name)
    records = {}
    for asset in sorted((SCRATCH / "data/encoder_weights").iterdir()):
        if not (asset / ".READY").is_file():
            continue
        records[asset.name] = {
            "source": (asset / "SOURCE").read_text().splitlines(),
            "files": (asset / "SHA256SUMS").read_text().splitlines(),
        }
    (target / "encoder-weights.json").write_text(json.dumps(records, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--accounting", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    job_accounting = {}
    for line in args.accounting.read_text().splitlines():
        job, elapsed, allocation, *_ = line.split("|")
        job_accounting[job] = int(elapsed), allocation
    shared_inputs(args.out)
    for run in sorted(args.runs.iterdir()):
        if (run / ".COMPLETE").is_file():
            output = args.out / f"{run.name}.tar.gz"
            if not output.is_file():
                run_record(run, output, job_accounting)


if __name__ == "__main__":
    main()
