#!/usr/bin/env bash
# Heard (telephone) push, VALIDATION only (commit b58b7ce). Stage 1: the final localise-then-plan configs of the
# multi-sound aux models on val_telephone (incumbent for the heard column) + none control; their aux rows give
# the distance scale k (Replica). Stage 2 (arm "k"): Replica comb with --aux-distance-scale K (env K).
# Usage: valtel-b58b7ce.sh <mp3d|replica> <seed> [k]. Re-entrant.
set -euo pipefail
S=/gpfs/scratch/th3482/projects/soundspaces_avnav; O=$S/runs/diag-loc-v1/valtel-b58b7ce; ds=$1; s=$2; stage=${3:-base}
E=$S/runs/diag-decoding-v1/source-$ds-b58b7ce  # per-dataset snapshot (data -> <ds>-v1); fixed after the first MP3D jobs ran on the Replica snapshot
if [[ $ds == mp3d ]]; then
  R=$S/runs/mp3d-5m-v1/mp3d_bin_gru2_map_ent02_aux1; V=mp3d_bin_gru2_map_ent02_aux1; C=$S/data/observations-habitat017-mp3d-v1
  SPL=$S/data/replica-v1/datasets/audionav/mp3d/v1/val_telephone/val_telephone.json.gz
  B=(--planner belief --belief-decay 0.85 --obstacle-radius 0.3 --handover 3 --engage-after 20); tag=aux1
else
  R=$S/runs/v100-5m-v1/bin_gru2_map_aux1; V=bin_gru2_map_aux1; C=$S/data/observations-habitat017-v1
  SPL=$S/data/replica-v1/datasets/audionav/replica/v1/val_telephone/val_telephone.json.gz
  others=(); for t in 101 202 303; do [[ $t == $s ]] || others+=($R-$t/best.pth); done
  B=(--planner belief --obstacle-radius 0.3 --stop-gate 0.5 --belief-decay 0.85 --handover 0.5 --belief-robust --aux-members ${others[@]}); tag=raux1
fi
c=$R-$s/best.pth
cd $E && sha256sum -c --quiet $E.sha256
ev(){ name=$1; shift
  [[ -f $O/$name/valT/metrics.json ]] && return 0
  mkdir -p $O/$name; sha256sum $c > $O/$name/checkpoint.sha256
  AVNAV_RUNTIME_HOME=$O/runtime-home-$ds-$s HF_MODULES_CACHE=$O/hf-modules-$ds-$s bash study/runtime.sh study.evaluate \
   --cache $C --out $O/$name/valT --variant $V --checkpoint $c \
   --split valT --split-path $SPL --sample --seed 2027 --workers 4 --temperature 1.0 "$@"; }
if [[ $stage == base ]]; then
  ev $tag-$s-final "${B[@]}"
  ev $tag-$s-none
else
  ev $tag-$s-k$stage "${B[@]}" --aux-distance-scale $stage
fi
