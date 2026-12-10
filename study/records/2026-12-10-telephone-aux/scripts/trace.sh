#!/usr/bin/env bash
# EXPLORATORY (val only): trace the 16 val_telephone episodes with the largest true-vs-truegr SPL loss (seed 101,
# diagtel-b58b7ce settings) to see why planning on the agent's own map detours. Snapshot 48f4740.
set -euo pipefail
S=/gpfs/scratch/th3482/projects/soundspaces_avnav; O=$S/runs/diag-path-v1; s=101
E=$S/runs/diag-decoding-v1/source-replica-48f4740
R=$S/runs/tel-5m-v2/tel_cnnbin_gru2_map_aux1; V=tel_cnnbin_gru2_map_aux1; c=$R-$s/best.pth
C=$S/data/observations-habitat017-v1; SPL=$O/val_telephone_worst16.json.gz
cd $E && sha256sum -c --quiet $E.sha256
ev(){ name=$1; shift; [[ -f $O/$name/valT/metrics.json ]] && return 0; mkdir -p $O/$name
  AVNAV_RUNTIME_HOME=$O/runtime-home HF_MODULES_CACHE=$O/hf-modules bash study/runtime.sh study.evaluate \
   --cache $C --out $O/$name/valT --variant $V --checkpoint $c --trace \
   --split valT --split-path $SPL --sample --seed 2027 --workers 4 --temperature 1.0 "$@"; }
ev true --planner true --obstacle-radius 0.3 --stop-gate 0.5 --belief-decay 0.85 --handover 0.5
ev truegr --planner true --planner-graph --obstacle-radius 0.3 --stop-gate 0.5 --belief-decay 0.85 --handover 0.5
