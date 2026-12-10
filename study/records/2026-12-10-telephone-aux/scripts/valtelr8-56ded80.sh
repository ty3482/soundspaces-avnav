#!/usr/bin/env bash
# Replica heard ROUND 8 (commit 56ded80): candidate #12 = comb + edge4 with the planner target = cell minimising the expected
# distance under the posterior tempered by the member count (softmax(logp/3)) instead of the posterior maximum. Pre-registered,
# no diagnostic tuning. Rule: adopt iff pooled episode-paired bootstrap 95% CI vs comb+edge4 (round 4, val_telephone, 3 seeds) lower bound > 0; then test once.
# LIMIT=n -> smoke dir.
# Usage: valtelr8-56ded80.sh <seed>; SPLIT=test for test. Re-entrant.
set -euo pipefail
S=/gpfs/scratch/th3482/projects/soundspaces_avnav; s=$1; a=edge4-med3; O=$S/runs/diag-loc-v1/valtelr8-56ded80
SPLIT=${SPLIT:-val}; [[ $SPLIT == test ]] && O=$S/runs/diag-loc-v1/testtelr8-56ded80
E=$S/runs/diag-decoding-v1/source-replica-56ded80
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
  --split $sp --split-path $SPL --sample --seed 2027 --workers 4 --temperature 1.0 "${B[@]}" --edge-cost 4 --belief-target median --belief-temper 3 ${LIMIT:+--limit $LIMIT}
