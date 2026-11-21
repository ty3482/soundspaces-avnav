"""Summarize new rollout and validation records from an active study."""

import argparse
import json
import math
from pathlib import Path
from statistics import median


def new_rows(log, offset):
    if not log.is_file():
        return [], offset
    values = []
    with log.open("rb") as stream:
        stream.seek(offset)
        while True:
            line = stream.readline()
            if not line.endswith(b"\n"):
                return values, offset
            values.append(json.loads(line))
            offset = stream.tell()


def summarize(runs, previous):
    manifest = json.loads((runs / "campaign.json").read_text())
    states = {}
    output = {}
    for label, job in manifest["jobs"].items():
        run = runs / label
        cursor = previous.get(label, {})
        rows, offset = new_rows(run / "train.jsonl", cursor.get("offset", 0))
        last = rows[-1] if rows else cursor.get("last")
        seen = set(cursor.get("validation", []))
        reported = {}
        for metric in sorted(run.glob("val-*.json")):
            if metric.name not in seen:
                reported[metric.name] = json.loads(metric.read_text())["summary"]
        states[label] = {"offset": offset, "last": last, "validation": sorted(seen | reported.keys())}
        if last is None:
            continue
        recent = rows[-20:]
        valid = all(math.isfinite(row[k]) for row in rows
                    for k in ("bc_loss", "policy_loss", "value_loss", "entropy") if k in row)
        rates = [row["samples_per_epoch"] / (row["rollout_seconds"] + row["optimizer_seconds"])
                 for row in recent if row.get("rollout_seconds", 0) > 0]
        data = {
            k: last[k] for k in ("steps", "stage", "mean_recent_reward", "mean_recent_success",
                                 "bc_loss", "policy_loss", "value_loss", "entropy") if k in last
        }
        output[label] = {
            "job": job, "new_updates": len(rows), "numeric_ok": valid,
            "steps_per_second": round(median(rates), 1) if rates else None,
            "validation": reported, "completed": (run / ".COMPLETE").is_file(), **data,
        }
    return states, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--state", required=True, type=Path)
    args = parser.parse_args()
    previous = json.loads(args.state.read_text()) if args.state.is_file() else {}
    states, result = summarize(args.runs, previous)
    temporary = args.state.with_suffix(".part")
    temporary.write_text(json.dumps(states) + "\n")
    temporary.replace(args.state)
    for label, row in result.items():
        print(label, json.dumps(row, allow_nan=False))


if __name__ == "__main__":
    main()
