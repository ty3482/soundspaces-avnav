#!/usr/bin/env bash
# HEARD-TASK (telephone) test of the final localise-then-plan configs (added 2026-12-09 after finding that the published "Heard"
# columns are the single-sound telephone task, not test_multiple / test_paired_heard). Configs exactly as pre-registered on
# validation (no tuning on telephone): MP3D = final-83a74d4 (belief d0.85 r03 h3 e20, snapshot source-mp3d-83a74d4); Replica =
# final-replica2-522cb28 (belief d0.85 r03 h0.5 gate 0.5 robust + aux heads of the other seeds, snapshot source-replica-522cb28).
# Telephone is NOT among the 73 training sounds of these multi-sound models (published heard models are trained on telephone).
# Control: same checkpoint without planner. Test once per seed. Usage: final-tel.sh <mp3d|replica> <seed>
set -euo pipefail
S=/gpfs/scratch/th3482/projects/soundspaces_avnav; O=$S/runs/diag-loc-v1/final-tel; ds=$1; s=$2
if [[ $ds == mp3d ]]; then
  E=$S/runs/diag-decoding-v1/source-mp3d-83a74d4; R=$S/runs/mp3d-5m-v1/mp3d_bin_gru2_map_ent02_aux1; V=mp3d_bin_gru2_map_ent02_aux1
  C=$S/data/observations-habitat017-mp3d-v1; SPL=$S/data/replica-v1/datasets/audionav/mp3d/v1/test_telephone/test_telephone.json.gz
  B=(--planner belief --belief-decay 0.85 --obstacle-radius 0.3 --handover 3 --engage-after 20); tag=aux1
else
  E=$S/runs/diag-decoding-v1/source-replica-522cb28; R=$S/runs/v100-5m-v1/bin_gru2_map_aux1; V=bin_gru2_map_aux1
  C=$S/data/observations-habitat017-v1; SPL=$S/data/replica-v1/datasets/audionav/replica/v1/test_telephone/test_telephone.json.gz
  others=(); for t in 101 202 303; do [[ $t == $s ]] || others+=($R-$t/best.pth); done
  B=(--planner belief --obstacle-radius 0.3 --stop-gate 0.5 --belief-decay 0.85 --handover 0.5 --belief-robust --aux-members ${others[@]}); tag=raux1
fi
c=$R-$s/best.pth
cd $E && sha256sum -c --quiet $E.sha256
ev(){ name=$1; shift
  [[ -f $O/$name/testT/metrics.json ]] && return 0
  mkdir -p $O/$name; sha256sum $c > $O/$name/checkpoint.sha256
  AVNAV_RUNTIME_HOME=$O/runtime-home-$ds-$s HF_MODULES_CACHE=$O/hf-modules-$ds-$s bash study/runtime.sh study.evaluate \
   --cache $C --out $O/$name/testT --variant $V --checkpoint $c \
   --split testT --split-path $SPL --sample --seed 2027 --workers 4 --temperature 1.0 "$@"; }
ev $tag-$s-none
ev $tag-$s-final "${B[@]}"
