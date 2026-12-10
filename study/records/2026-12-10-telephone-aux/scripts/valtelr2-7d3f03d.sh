#!/usr/bin/env bash
# Replica heard (telephone) ROUND 2, VALIDATION only (commit 7d3f03d). Base = selected tel-aux comb
# (val 82.9, test 87.3). Pre-registered candidates (TASK_STATE 2026-12-10 03:20), each one change to comb:
#   fit   = --belief-robust-table robust-fit-valT-telaux.json (robust likelihood refit on the tel-aux comb
#           val_telephone aux rows of all 3 seeds; fitted on the same val episodes -> val optimistic)
#   oc4   = --obstacle-cost 4 ; oc16 = --obstacle-cost 16 (default 8)
# Rule: adopt the candidate with the highest mean val_telephone SPL iff its episode-paired bootstrap 95% CI
# vs comb (pooled over seeds) has lower bound > 0; then test_telephone once.
# Usage: valtelr2-7d3f03d.sh <seed> <fit|oc4|oc16>. Re-entrant.
set -euo pipefail
S=/gpfs/scratch/th3482/projects/soundspaces_avnav; s=$1; a=$2; O=$S/runs/diag-loc-v1/valtelr2-7d3f03d
SPLIT=${SPLIT:-val}; [[ $SPLIT == test ]] && O=$S/runs/diag-loc-v1/testtelr2-7d3f03d
E=$S/runs/diag-decoding-v1/source-replica-7d3f03d
R=$S/runs/tel-5m-v2/tel_cnnbin_gru2_map_aux1; V=tel_cnnbin_gru2_map_aux1; c=$R-$s/best.pth
C=$S/data/observations-habitat017-v1; SPL=$S/data/replica-v1/datasets/audionav/replica/v1/${SPLIT}_telephone/${SPLIT}_telephone.json.gz
others=(); for t in 101 202 303; do [[ $t == $s ]] || others+=($R-$t/best.pth); done
B=(--planner belief --obstacle-radius 0.3 --stop-gate 0.5 --belief-decay 0.85 --handover 0.5 --belief-robust --aux-members ${others[@]})
case $a in
  fit) X=(--belief-robust-table $S/runs/diag-loc-v1/robust-fit-valT-telaux.json) ;;
  oc4) X=(--obstacle-cost 4) ;;
  oc16) X=(--obstacle-cost 16) ;;
  *) echo "unknown arm $a"; exit 2 ;;
esac
sp=valT; [[ $SPLIT == test ]] && sp=testT
cd $E && sha256sum -c --quiet $E.sha256
name=traux1-$s-$a; [[ -f $O/$name/$sp/metrics.json ]] && exit 0
mkdir -p $O/$name; sha256sum $c > $O/$name/checkpoint.sha256
AVNAV_RUNTIME_HOME=$O/runtime-home-$s-$a HF_MODULES_CACHE=$O/hf-modules-$s-$a bash study/runtime.sh study.evaluate \
  --cache $C --out $O/$name/$sp --variant $V --checkpoint $c \
  --split $sp --split-path $SPL --sample --seed 2027 --workers 4 --temperature 1.0 "${B[@]}" "${X[@]}"
