"""Apply the Replica campaign retention policy to verified, inactive runs."""

import argparse
import json
import os
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

from study.monitor import TERMINAL, query
from study.reproduction import SCRATCH, file_hash
from study.summarize import SEEDS, VARIANTS


MIN_AGE_SECONDS = 3 * 24 * 60 * 60
PREPARATION = {
    "demo-smoke-29991692": "29991692",
    "l40s-combined-29990568": "29990568",
    "numerics-control-29991831": "29991831",
    "official-29991478": "29991478",
    "resume-smoke-29991520": "29991520",
    "resume-smoke-29991609-combined": "29991609",
    "smoke-29991345": "29991345",
    "smoke-29991423": "29991423",
    "smoke-29991472": "29991472",
    "smoke-29991507": "29991507",
    "smoke-29991519": "29991519",
}


def tree_stats(path):
    def walk_error(error):
        raise error

    first = path.lstat()
    allocated = first.st_blocks * 512
    updated = first.st_mtime
    for directory, dirs, files in os.walk(path, followlinks=False, onerror=walk_error):
        for item in dirs + files:
            status = (Path(directory) / item).lstat()
            allocated += status.st_blocks * 512
            updated = max(updated, status.st_mtime)
    return allocated, updated


def write_receipt(path, data):
    temporary = path.with_suffix(".part")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def current_states(ids):
    rows = query("sacct", "-X", "-nP", "-j", ",".join(sorted(ids)), "-o", "JobIDRaw,State%30")
    states = {row[0]: row[1].split()[0].rstrip("+") for row in rows}
    if any(states.get(job) not in TERMINAL for job in ids):
        raise ValueError(f"Missing or active run in Slurm accounting: {states}")
    return states


def formal_plan(runs, reports):
    campaign = json.loads((runs / "campaign.json").read_text())
    checks = json.loads((reports / "checkpoint-audit.json").read_text())
    expected_runs = {f"{variant}-{seed}" for variant in VARIANTS for seed in SEEDS}
    if set(checks) != expected_runs or set(campaign["jobs"]) != expected_runs:
        raise ValueError("Published checkpoint audit does not cover the entire campaign")
    plan = {}
    job_ids = set(PREPARATION.values())
    project = Path(__file__).resolve().parents[1]
    for name, audit in checks.items():
        run = runs / name
        if not (run / ".COMPLETE").is_file() or run.is_symlink():
            raise ValueError(f"Formal run is incomplete or has moved: {run}")
        with tarfile.open(reports / "reproduction" / f"{name}.tar.gz") as archive:
            record = json.load(archive.extractfile("run.json"))
        commit, tree = (run / "git-revision.txt").read_text().splitlines()
        reachable_tree = subprocess.check_output(
            ["git", "-C", str(project), "rev-parse", f"{commit}^{{tree}}"], text=True
        ).strip()
        subprocess.run(
            ["git", "-C", str(project), "merge-base", "--is-ancestor", commit, "HEAD"], check=True
        )
        if (commit != campaign["commit"] or reachable_tree != tree
                or record["commit"] != commit or record["tree"] != tree):
            raise ValueError(f"Source tree is unavailable in the home repository: {run}")
        job_ids.update(segment["job"] for segment in record["segments"])
        for name_on_disk in ("best", "last"):
            checkpoint = run / f"{name_on_disk}.pth"
            expected = audit[f"{name_on_disk}_sha256"]
            if (checkpoint.is_symlink() or file_hash(checkpoint) != expected
                    or record["weights"][checkpoint.name]["sha256"] != expected):
                raise ValueError(f"Export changed after checkpoint audit: {checkpoint}")
        if audit["rolling_checkpoints"].keys() != {"resume-0.pth", "resume-1.pth"}:
            raise ValueError(f"Unexpected rolling checkpoints in {run}")
        for name_on_disk, evidence in audit["rolling_checkpoints"].items():
            checkpoint = run / name_on_disk
            if checkpoint.is_symlink() or file_hash(checkpoint) != evidence["sha256"]:
                raise ValueError(f"Rolling checkpoint changed after audit: {checkpoint}")
        files = sorted(audit["rolling_checkpoints"])
        if audit["best_last_identical"]:
            files.append("last.pth")
        directories = [folder for folder in ("source", "runtime-home", "hf-modules")
                       if (run / folder).is_dir()]
        plan[name] = {"files": files, "directories": directories, "weights": audit}
    states = current_states(job_ids)
    if any(states[job] != "COMPLETED" for job in campaign["jobs"].values()):
        raise ValueError("The formal campaign contains an unsuccessful Slurm job")
    return plan


def build_plan(runs, reports):
    formal = formal_plan(runs, reports)
    outputs = {str(runs / name): details for name, details in formal.items()}
    for name in PREPARATION:
        run = runs.parent / name
        if not run.is_dir() or run.is_symlink():
            raise ValueError(f"Preparation run changed location: {run}")
        files = [str(path.relative_to(run)) for path in sorted(run.rglob("*.pth"))]
        if name == "demo-smoke-29991692":
            files.append("demo.mp4")
        outputs[str(run)] = {"files": files, "directories": []}
    return outputs


def preflight(outputs):
    latest = 0
    for name, targets in outputs.items():
        size, modified = tree_stats(Path(name))
        targets["allocated_before"] = size
        latest = max(latest, modified)
    eligible_at = latest + MIN_AGE_SECONDS
    if eligible_at > time.time():
        timestamp = time.strftime("%F %T %Z", time.localtime(eligible_at))
        raise ValueError(f"Newest run output becomes eligible at {timestamp}")


def apply(run, targets):
    weights = targets.get("weights")
    for name in targets["files"]:
        path = run / name
        if name == "last.pth" and weights:
            link = run / ".retention-last.pth"
            link.symlink_to("best.pth")
            os.replace(link, path)
        else:
            path.unlink()
    for name in targets["directories"]:
        path = run / name
        if path.is_symlink():
            raise ValueError(f"Retention target changed into a link: {path}")
        for directory, _, _ in os.walk(path, followlinks=False):
            os.chmod(directory, os.stat(directory).st_mode | 0o200)
        shutil.rmtree(path)
    if weights:
        last = weights["best_sha256"] if weights["best_last_identical"] else weights["last_sha256"]
        for name, digest in (("best.pth", weights["best_sha256"]), ("last.pth", last)):
            if file_hash(run / name) != digest:
                raise ValueError(f"Retained file SHA differs: {run / name}")
        targets["retained_sha256"] = {"best.pth": weights["best_sha256"], "last.pth": last}
    targets["allocated_bytes_released"] = targets["allocated_before"] - tree_stats(run)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--published-report", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    if args.runs.resolve(strict=True) != SCRATCH / "runs/replica-5m-v1":
        raise ValueError("This retention policy is scoped to the Replica 5M campaign")
    if args.plan.exists() or (args.published_report / "retention.json").exists():
        raise FileExistsError("Existing retention record requires review before retry")
    if not (args.published_report / "report.md").is_file():
        raise ValueError("The final report and reproduction records must be published first")
    outputs = build_plan(args.runs, args.published_report)
    preflight(outputs)
    write_receipt(args.plan, outputs)
    if args.apply:
        for name, targets in outputs.items():
            apply(Path(name), targets)
        receipt = {
            "allocated_bytes_released": sum(
                info["allocated_bytes_released"] for info in outputs.values()
            ),
            "runs": outputs,
        }
        write_receipt(args.published_report / "retention.json", receipt)
        print(f"Released {receipt['allocated_bytes_released']} allocated bytes.", flush=True)


if __name__ == "__main__":
    main()
