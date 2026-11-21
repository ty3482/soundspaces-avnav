#!/usr/bin/env bash
set -euo pipefail
scratch=/gpfs/scratch/th3482/projects/soundspaces_avnav
runs=$1
official=$2
output=$3
mkdir "$output"
ids=$(cut -f1 "$runs"/*-*/slurm-segments.tsv | LC_ALL=C sort -u | paste -sd, -)
test -n "$ids"
/cm/shared/apps/slurm/current/bin/sacct -X -nP -j "$ids" \
  --format=JobIDRaw,ElapsedRaw,AllocTRES%180 > "$output/accounting.tsv"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
unset PYTHONPATH
python3 -m study.summarize --runs "$runs" --accounting "$output/accounting.tsv" \
  --out "$output/summary.json"
python3 -m study.reproduction --runs "$runs" --accounting "$output/accounting.tsv" \
  --out "$output/reproduction"
PYTHONPATH="$scratch/envs/report-v1" python3 -m study.report \
  --summary "$output/summary.json" --official "$official" \
  --demo "$runs/media-v1/demo.mp4" --out "$output/delivery"
touch "$output/.COMPLETE"
