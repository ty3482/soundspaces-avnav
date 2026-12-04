#!/usr/bin/env bash
# Sampled-action evaluation of retained checkpoints on an explicit split file (diagnostics).
# Usage: eval_split.sh <code-snapshot> <split-file> <label> <out-root> <run-dir>:<ckpt-file>...
# Each result goes to <out-root>/<run-name>/<ckpt-stem>/<label>/metrics.json; finished
# results are skipped, so the job is re-entrant. The variant is the run name without seed.
# EVAL_EXTRA (environment) is appended to the evaluate call, e.g. "--temperature 0.5".
set -euo pipefail
code=$1; split_file=$2; label=$3; out_root=$4; shift 4
scratch=/gpfs/scratch/th3482/projects/soundspaces_avnav
cd "$code"
sha256sum -c --quiet "$code.sha256"
for spec in "$@"; do
  run_dir=${spec%%:*}; ckpt=${spec##*:}
  run=$(basename "$run_dir"); variant=${run%-*}
  out=$out_root/$run/${ckpt%.pth}
  [[ -f "$out/$label/metrics.json" ]] && continue
  mkdir -p "$out"
  sha256sum "$run_dir/$ckpt" > "$out/checkpoint.sha256"
  export AVNAV_RUNTIME_HOME="$out/runtime-home" HF_MODULES_CACHE="$out/hf-modules"
  cache="$scratch/data/observations-habitat017-v1"
  [[ $variant == mp3d_* ]] && cache="$scratch/data/observations-habitat017-mp3d-v1"
  bash study/runtime.sh study.evaluate --cache "$cache" \
    --out "$out/$label" --variant "$variant" --checkpoint "$run_dir/$ckpt" \
    --split "$label" --split-path "$split_file" --sample --seed 2027 --workers 4 ${EVAL_EXTRA:-}
done
