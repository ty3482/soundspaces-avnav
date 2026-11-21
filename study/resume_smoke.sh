#!/usr/bin/env bash
set -euo pipefail
scratch=/gpfs/scratch/th3482/projects/soundspaces_avnav
variant=${1:-baseline}
out="$scratch/runs/resume-smoke-$SLURM_JOB_ID-$variant"
export AVNAV_RUNTIME_HOME="$out/runtime-home"
updates=4
stop=2
if [[ "$variant" == combined ]]; then
  updates=20
  stop=1
fi
run() {
  bash study/runtime.sh study.train --cache "$scratch/data/observations-habitat017-v1" \
    --variant "$variant" --seed 101 --steps "$((750 * updates))" --smoke --val-limit 5 --trace "$@"
}
run --out "$out/continuous"
run --out "$out/resumed" --stop-after "$stop"
run --out "$out/resumed" --resume
python3 - "$out" "$updates" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
def trace(path):
    return [json.loads(line)["trajectory_rng_sha256"] for line in path.read_text().splitlines()]
control = trace(root / "continuous/train.jsonl")
resumed = trace(root / "resumed/train.jsonl")
assert len(control) == int(sys.argv[2])
assert resumed == control, (control, resumed)
print("Continuous and resumed trajectory/RNG hashes matched:", *control)
PY
touch "$out/.COMPLETE"
