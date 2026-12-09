#!/usr/bin/env bash
# FINAL Replica localise-then-plan evaluation (pre-registered 2026-12-09 07:20 ET, TASK_STATE): aux1 Replica final best.pth of one
# seed, no planner vs belief agent (decay 0.85, obstacle radius 0.3, handover 1, aux stop gate 0.5), T=1 sampled protocol, on val
# heard (val_paired_heard) / unheard (val_multiple_unheard) and test paired heard / unheard (run once). Usage: final-replica-83a74d4.sh <seed>
set -euo pipefail
S=/gpfs/scratch/th3482/projects/soundspaces_avnav; O=$S/runs/diag-loc-v1/final-replica-83a74d4; E=$S/runs/diag-decoding-v1/source-replica-83a74d4
s=$1; run=$S/runs/v100-5m-v1/bin_gru2_map_aux1-$s
test -f $run/.COMPLETE || test -f $run/completed.json || { echo "training of seed $s not complete"; exit 1; }
c=$run/best.pth
cd $E && sha256sum -c --quiet $E.sha256
ev(){ name=$1; L=$2; SPL=$3; shift 3
  [[ -f $O/$name/$L/metrics.json ]] && return 0
  mkdir -p $O/$name; sha256sum $c > $O/$name/checkpoint.sha256
  AVNAV_RUNTIME_HOME=$O/runtime-home-$s HF_MODULES_CACHE=$O/hf-modules-$s bash study/runtime.sh study.evaluate \
   --cache $S/data/observations-habitat017-v1 --out $O/$name/$L --variant bin_gru2_map_aux1 --checkpoint $c \
   --split $L --split-path $SPL --sample --seed 2027 --workers 4 --temperature 1.0 "$@"; }
B="--planner belief --belief-decay 0.85 --obstacle-radius 0.3 --handover 1 --stop-gate 0.5"
for pair in "valH $S/runs/diag-valheard-v1/split/val_paired_heard.json.gz" \
            "valU $S/data/replica-v1/datasets/audionav/replica/v1/val_multiple_unheard/val_multiple_unheard.json.gz" \
            "testH $E/splits/LATEST/test_paired_heard.json.gz" "testU $E/splits/LATEST/test_paired_unheard.json.gz"; do
  set -- $pair
  ev raux1-$s-none $1 $2
  ev raux1-$s-belief $1 $2 $B
done
