#!/usr/bin/env bash
# FINAL MP3D localise-then-plan evaluation (pre-registered 2026-12-09 06:20 ET, TASK_STATE): aux1 final best.pth of one seed,
# no planner vs belief agent (decay 0.85, obstacle radius 0.3, handover 3, engage after 20), T=1 sampled protocol,
# on val heard/unheard (confirmation) and test heard/unheard (run once). Commit 83a74d4 snapshot. Usage: final-83a74d4.sh <seed>
set -euo pipefail
S=/gpfs/scratch/th3482/projects/soundspaces_avnav; O=$S/runs/diag-loc-v1/final-83a74d4; E=$S/runs/diag-decoding-v1/source-mp3d-83a74d4
s=$1; D=$S/data/replica-v1/datasets/audionav/mp3d/v1
run=$S/runs/mp3d-5m-v1/mp3d_bin_gru2_map_ent02_aux1-$s
test -f $run/.COMPLETE || test -f $run/completed.json || { echo "training of seed $s not complete"; exit 1; }
c=$run/best.pth
cd $E && sha256sum -c --quiet $E.sha256
ev(){ name=$1; L=$2; sp=$3; shift 3
  [[ -f $O/$name/$L/metrics.json ]] && return 0
  mkdir -p $O/$name; sha256sum $c > $O/$name/checkpoint.sha256
  AVNAV_RUNTIME_HOME=$O/runtime-home-$s HF_MODULES_CACHE=$O/hf-modules-$s bash study/runtime.sh study.evaluate \
   --cache $S/data/observations-habitat017-mp3d-v1 --out $O/$name/$L --variant mp3d_bin_gru2_map_ent02_aux1 --checkpoint $c \
   --split $L --split-path $D/$sp/$sp.json.gz --sample --seed 2027 --workers 4 --temperature 1.0 "$@"; }
B="--planner belief --belief-decay 0.85 --obstacle-radius 0.3 --handover 3 --engage-after 20"
for pair in "valH val_multiple" "valU val_multiple_unheard" "testH test_multiple" "testU test_multiple_unheard"; do
  set -- $pair
  ev aux1-$s-none $1 $2
  ev aux1-$s-belief $1 $2 $B
done
