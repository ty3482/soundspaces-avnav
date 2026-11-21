"""Watch only this study's Slurm jobs, emitting state changes and timed reviews."""

import argparse
import json
import subprocess
import time
from collections import Counter
from pathlib import Path

from study.progress import summarize


SLURM = Path("/cm/shared/apps/slurm/current/bin")
TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "OUT_OF_MEMORY", "TIMEOUT", "NODE_FAIL",
            "BOOT_FAIL", "PREEMPTED", "DEADLINE", "REVOKED"}


def query(command, *arguments):
    output = subprocess.run(
        [str(SLURM / command), *arguments], check=True, capture_output=True,
        text=True, timeout=45,
    ).stdout
    return [row.strip().split("|") for row in output.splitlines() if row.strip()]


def scan(jobs, previous):
    ids = ",".join(jobs)
    pending = {job: reason for job, reason in query("squeue", "-h", "-j", ids, "-o", "%i|%r")}
    rows = query("sacct", "-X", "-nP", "-j", ids,
                 "-o", "JobIDRaw,State%30,ElapsedRaw,ExitCode,NodeList")
    now = time.time()
    states = dict(previous)
    changes = []
    for job, raw_state, elapsed, exit_code, node in rows:
        if job not in jobs:
            continue
        state = raw_state.split()[0].rstrip("+")
        prior = previous.get(job, {})
        row = {"job": job, "label": jobs[job]["label"], "state": state, "elapsed": int(elapsed),
               "exit": exit_code, "node": node}
        reason = pending.get(job, "")
        if state != prior.get("state"):
            row["since"] = now
            changes.append(row.copy())
        else:
            row["since"] = prior["since"]
        row["warned_pending"] = prior.get("warned_pending", False)
        row["warned_stall"] = prior.get("warned_stall")
        if (state == "PENDING" and (reason in ("Resources", "Priority") or reason.startswith("QOSMax"))
                and now - row["since"] > 3600 and not row["warned_pending"]):
            row["warned_pending"] = True
            changes.append({**row, "event": "queue_review", "reason": reason})
        if state == "RUNNING" and jobs[job].get("progress"):
            progress = Path(jobs[job]["progress"])
            mtime = progress.stat().st_mtime if progress.is_file() else row["since"]
            if now - mtime > 900 and row["warned_stall"] != mtime:
                row["warned_stall"] = mtime
                changes.append({**row, "event": "no_recent_progress", "log": str(progress)})
        states[job] = row
    return states, changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--resume-state", required=True, type=Path)
    parser.add_argument("--review-minutes", type=int, default=30)
    parser.add_argument("--initial-review-minutes", type=int)
    parser.add_argument("--campaign", type=Path)
    parser.add_argument("--progress-state", type=Path)
    args = parser.parse_args()
    if bool(args.campaign) != bool(args.progress_state):
        parser.error("--campaign and --progress-state must be used together")
    states = json.loads(args.resume_state.read_text()) if args.resume_state.is_file() else {}
    initial_minutes = (args.review_minutes if args.initial_review_minutes is None
                       else args.initial_review_minutes)
    next_review = time.monotonic() + initial_minutes * 60
    query_failures = 0
    while True:
        jobs = json.loads(args.spec.read_text())
        try:
            states, changes = scan(jobs, states)
        except (OSError, subprocess.SubprocessError) as error:
            query_failures += 1
            print(json.dumps({"event": "slurm_query_error", "details": str(error),
                              "consecutive_failures": query_failures}), flush=True)
            if query_failures >= 3:
                raise SystemExit(1)
            time.sleep(30)
            continue
        if query_failures:
            print(json.dumps({"event": "slurm_query_recovered",
                              "consecutive_failures": query_failures}), flush=True)
            query_failures = 0
        if changes:
            temporary = args.resume_state.with_suffix(".part")
            temporary.write_text(json.dumps(states, indent=2) + "\n")
            temporary.replace(args.resume_state)
            print(json.dumps({"event": "state_changes", "jobs": changes}), flush=True)
        if jobs and all(states.get(job, {}).get("state") in TERMINAL for job in jobs):
            return
        if time.monotonic() >= next_review:
            review = {"event": "scheduled_review",
                      "job_counts": dict(Counter(states.get(job, {}).get("state", "UNKNOWN")
                                                 for job in jobs))}
            if args.campaign:
                progress = (json.loads(args.progress_state.read_text())
                            if args.progress_state.is_file() else {})
                current, summary = summarize(args.campaign, progress)
                temporary = args.progress_state.with_suffix(".part")
                temporary.write_text(json.dumps(current) + "\n")
                temporary.replace(args.progress_state)
                review["metrics"] = summary
            print(json.dumps(review, allow_nan=False), flush=True)
            next_review += args.review_minutes * 60
        time.sleep(25)


if __name__ == "__main__":
    main()
