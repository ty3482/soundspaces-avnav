#!/usr/bin/env bash
# Heard (telephone) push, line B: TEST (once) of the val-selected config of the telephone-trained aux models (runs/tel-5m-v2, commit b58b7ce)
# on val_telephone, same 500 episodes / T=1 sampled protocol as valtel-b58b7ce (incumbent bars: Replica comb 71.9,
# MP3D final 76.5). Pre-registered arms (TASK_STATE 2026-12-09 15:24/15:47):
#   Replica: none | b1 = belief d0.85 r0.3 h1 gate0.5 (final-replica-83a74d4 config) | comb = belief d0.85 r0.3 h0.5
#            gate0.5 robust + aux heads of the other two tel-aux seeds (final-replica2-522cb28 config)
#   MP3D:    none | final = belief d0.85 r0.3 h3 engage 20 (final-83a74d4 config)
# Selection: highest mean val_telephone SPL over {incumbent, these arms}; then test_telephone once.
# Usage: testtelaux-b58b7ce.sh <mp3d|replica> <seed> <arm selected on val>. Runs none (control) + that arm only. Env CK (checkpoint file name, default best.pth),
# LIMIT (episodes; smoke only, writes under smoke/), OUT (override output root). Re-entrant.
set -euo pipefail
S=/gpfs/scratch/th3482/projects/soundspaces_avnav; ds=$1; s=$2; CK=${CK:-best.pth}
O=${OUT:-$S/runs/diag-loc-v1/testtelaux-b58b7ce}; lim=(); [[ -n ${LIMIT:-} ]] && lim=(--limit $LIMIT)
E=$S/runs/diag-decoding-v1/source-$ds-b58b7ce
if [[ $ds == mp3d ]]; then
  R=$S/runs/tel-5m-v2/mp3d_tel_cnnbin_gru2_map_ent02_aux1; V=mp3d_tel_cnnbin_gru2_map_ent02_aux1
  C=$S/data/observations-habitat017-mp3d-v1; SPL=$S/data/replica-v1/datasets/audionav/mp3d/v1/test_telephone/test_telephone.json.gz
  ARMS=(final); A_final=(--planner belief --belief-decay 0.85 --obstacle-radius 0.3 --handover 3 --engage-after 20); tag=taux1
else
  R=$S/runs/tel-5m-v2/tel_cnnbin_gru2_map_aux1; V=tel_cnnbin_gru2_map_aux1
  C=$S/data/observations-habitat017-v1; SPL=$S/data/replica-v1/datasets/audionav/replica/v1/test_telephone/test_telephone.json.gz
  others=(); for t in 101 202 303; do [[ $t == $s ]] || others+=($R-$t/$CK); done
  ARMS=(b1 comb)
  A_b1=(--planner belief --belief-decay 0.85 --obstacle-radius 0.3 --handover 1 --stop-gate 0.5)
  A_comb=(--planner belief --obstacle-radius 0.3 --stop-gate 0.5 --belief-decay 0.85 --handover 0.5 --belief-robust --aux-members ${others[@]})
  tag=traux1
fi
c=$R-$s/$CK
cd $E && sha256sum -c --quiet $E.sha256
ev(){ name=$1; shift
  [[ -f $O/$name/testT/metrics.json ]] && return 0
  mkdir -p $O/$name; sha256sum $c > $O/$name/checkpoint.sha256
  AVNAV_RUNTIME_HOME=$O/runtime-home-$ds-$s HF_MODULES_CACHE=$O/hf-modules-$ds-$s bash study/runtime.sh study.evaluate \
   --cache $C --out $O/$name/testT --variant $V --checkpoint $c \
   --split testT --split-path $SPL --sample --seed 2027 --workers 4 --temperature 1.0 "${lim[@]}" "$@"; }
ev $tag-$s-none
a=$3; [[ " ${ARMS[*]} " == *" $a "* ]] || { echo "unknown arm $a"; exit 2; }
v="A_$a[@]"; ev $tag-$s-$a "${!v}"
