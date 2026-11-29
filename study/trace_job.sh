#!/usr/bin/env bash
# Trace one evaluation of a formal checkpoint step by step.
# Usage: trace_job.sh <variant>-<seed> <greedy|sampled> <eval-seed> <out-root> <code-snapshot>
set -euo pipefail
run=$1; mode=$2; eval_seed=$3; out_root=$4; code=$5
scratch=/gpfs/scratch/th3482/projects/soundspaces_avnav
src_run=$scratch/runs/replica-5m-v1/$run
out=$out_root/$run-unheard-$mode-$eval_seed
variant=${run%-*}
cd "$code"
sha256sum -c --quiet "$code.sha256"
mkdir -p "$out"
sha256sum "$src_run/best.pth" > "$out/best.sha256"
export AVNAV_RUNTIME_HOME="$out/runtime-home" HF_MODULES_CACHE="$out/hf-modules"
flag=(); [[ $mode == sampled ]] && flag=(--sample)
bash study/runtime.sh study.trace_eval --cache "$scratch/data/observations-habitat017-v1" \
  --out "$out" --variant "$variant" --checkpoint "$src_run/best.pth" \
  --split test_paired_unheard --split-path splits/LATEST/test_paired_unheard.json.gz \
  --seed "$eval_seed" "${flag[@]}"
touch "$out/.COMPLETE"
