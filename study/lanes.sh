#!/usr/bin/env bash
# Run several independent formal runs in one Slurm allocation (one GPU, shared).
# Usage: lanes.sh <worktree> <runs-root> <steps> "<variant>:<seed> <variant>:<seed> ..." [train args...]
# Each lane is an ordinary study/run_job.sh run with its own run directory, snapshot,
# lock, log and seed; nothing is derived from the lane index. A lane whose run is
# complete is skipped, a lane that already started resumes, so the job is re-entrant.
set -uo pipefail
worktree=$1; root=$2; steps=$3; lanes=$4; shift 4
mkdir -p "$root/logs"
pids=(); names=()
for spec in $lanes; do
  variant=${spec%%:*}; seed=${spec##*:}; run_dir=$root/$variant-$seed
  log=$root/logs/$variant-$seed-lane-${SLURM_JOB_ID:-local}.log
  if [[ -f $run_dir/.COMPLETE ]]; then echo "skip complete lane $variant-$seed"; continue; fi
  if [[ -e $run_dir/source ]]; then
    bash "$worktree/study/run_job.sh" --resume "$run_dir" "$variant" "$seed" "$steps" "$@" > "$log" 2>&1 &
  else
    bash "$worktree/study/run_job.sh" "$worktree" "$run_dir" "$variant" "$seed" "$steps" "$@" > "$log" 2>&1 &
  fi
  pids+=($!); names+=("$variant-$seed")
done
status=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then echo "lane ${names[$i]} finished"; else echo "lane ${names[$i]} FAILED"; status=1; fi
done
exit $status
