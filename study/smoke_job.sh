#!/usr/bin/env bash
set -euo pipefail
scratch=/gpfs/scratch/th3482/projects/soundspaces_avnav
cache="$scratch/data/observations-habitat017-v1"
out="$scratch/runs/smoke-${SLURM_JOB_ID}"
export AVNAV_RUNTIME_HOME="$out/runtime-home"
mkdir -p "$out"
if [[ -z "${AVNAV_SMOKE_VARIANTS:-}" ]]; then
  if [[ "${AVNAV_SKIP_OFFICIAL:-0}" != 1 ]]; then
    bash study/runtime.sh study.evaluate --cache "$cache" --out "$out/official" \
      --variant official --checkpoint data/pretrained_weights/audionav/av_nav/replica/heard.pth \
      --split test_telephone --sample --limit 20
  fi
  bash study/runtime.sh study.evaluate --cache "$cache" --out "$out/random-val" \
    --variant random --split val_multiple_unheard --workers 4
fi
for variant in ${AVNAV_SMOKE_VARIANTS:-baseline vision audio memory training combined}; do
  bash study/runtime.sh study.train --cache "$cache" --out "$out/$variant" \
    --variant "$variant" --seed 101 --steps 7500 --smoke --val-limit 20
done
touch "$out/.COMPLETE"
