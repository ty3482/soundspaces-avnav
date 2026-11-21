"""Read the next new line from a durable monitoring job log."""

import argparse
import json
import subprocess
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--monitor-id", required=True)
    parser.add_argument("--events", required=True, type=Path)
    parser.add_argument("--cursor", required=True, type=Path)
    parser.add_argument("--seconds", type=int, default=900)
    args = parser.parse_args()
    offset = int(args.cursor.read_text()) if args.cursor.is_file() else 0
    started = time.monotonic()
    check = started
    while time.monotonic() - started < args.seconds:
        if args.events.is_file():
            with args.events.open("rb") as stream:
                stream.seek(offset)
                line = stream.readline()
                if line.endswith(b"\n"):
                    result = json.loads(line)
                    temporary = args.cursor.with_suffix(".part")
                    temporary.write_text(f"{stream.tell()}\n")
                    temporary.replace(args.cursor)
                    print(json.dumps(result), flush=True)
                    return
        now = time.monotonic()
        if now >= check:
            result = subprocess.run(
                ["/cm/shared/apps/slurm/current/bin/sacct", "-X", "-nP", "-j",
                 args.monitor_id, "-o", "State%30,ExitCode"], check=True,
                capture_output=True, text=True, timeout=20,
            )
            state = result.stdout.strip()
            if state and state.split("|")[0] not in {"RUNNING", "PENDING", "COMPLETING", "CONFIGURING"}:
                print(json.dumps({"event": "monitor_exit", "state": state}), flush=True)
                return
            check = now + 60
        time.sleep(10)


if __name__ == "__main__":
    main()
