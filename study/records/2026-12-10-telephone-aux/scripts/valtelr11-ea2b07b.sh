#!/usr/bin/env bash
# Replica heard ROUND 11 (commit ea2b07b): candidate #14 = comb + edge4 + level evidence in the belief (--level-model 0.694 9.71:
# alpha and AR(1)-inflated sigma fitted on 360 TRAINING-scene episodes, runs/level-v1/level_fit_train.json; no val tuning).
# Rule: adopt iff pooled episode-paired bootstrap 95% CI vs comb+edge4 (round 4, val_telephone, 3 seeds) lower bound > 0;
# then test once. LIMIT=n -> smoke dir.
# Usage: valtelr11-ea2b07b.sh <seed>; SPLIT=test for test. Re-entrant.
set -euo pipefail
S=/gpfs/scratch/th3482/projects/soundspaces_avnav; s=$1; a=edge4-lev; O=$S/runs/diag-loc-v1/valtelr11-ea2b07b
SPLIT=${SPLIT:-val}; [[ $SPLIT == test ]] && O=$S/runs/diag-loc-v1/testtelr11-ea2b07b
E=$S/runs/diag-decoding-v1/source-replica-ea2b07b
R=$S/runs/tel-5m-v2/tel_cnnbin_gru2_map_aux1; V=tel_cnnbin_gru2_map_aux1; c=$R-$s/best.pth
C=$S/data/observations-habitat017-v1; SPL=$S/data/replica-v1/datasets/audionav/replica/v1/${SPLIT}_telephone/${SPLIT}_telephone.json.gz
others=(); for t in 101 202 303; do [[ $t == $s ]] || others+=($R-$t/best.pth); done
B=(--planner belief --obstacle-radius 0.3 --stop-gate 0.5 --belief-decay 0.85 --handover 0.5 --belief-robust --aux-members ${others[@]})
sp=valT; [[ $SPLIT == test ]] && sp=testT
cd $E && sha256sum -c --quiet $E.sha256
[[ -n ${LIMIT:-} ]] && O=$O-smoke
name=traux1-$s-$a; [[ -f $O/$name/$sp/metrics.json ]] && exit 0
mkdir -p $O/$name; sha256sum $c > $O/$name/checkpoint.sha256
AVNAV_RUNTIME_HOME=$O/runtime-home-$s HF_MODULES_CACHE=$O/hf-modules-$s bash study/runtime.sh study.evaluate \
  --cache $C --out $O/$name/$sp --variant $V --checkpoint $c \
  --split $sp --split-path $SPL --sample --seed 2027 --workers 4 --temperature 1.0 "${B[@]}" --edge-cost 4 --level-model 0.694 9.71 ${LIMIT:+--limit $LIMIT}
