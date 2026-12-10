#!/usr/bin/env bash
# Replica heard ROUND 12 (commit 6fa59c3): candidate #15 = adopted config (comb + edge4 + level evidence) with the attenuation
# slope profiled per cell over {0.4,0.55,0.7,0.85,1.0} (= range of per-scene alphas fitted on the 9 TRAINING scenes, 0.39-1.06;
# sigma 9.71 unchanged; no val tuning). Rule: adopt iff pooled episode-paired bootstrap 95% CI vs the round-11 config
# (val_telephone, 3 seeds) lower bound > 0; then test once. LIMIT=n -> smoke dir.
# Usage: valtelr12-6fa59c3.sh <seed>; SPLIT=test for test. Re-entrant.
set -euo pipefail
S=/gpfs/scratch/th3482/projects/soundspaces_avnav; s=$1; a=edge4-leva; O=$S/runs/diag-loc-v1/valtelr12-6fa59c3
SPLIT=${SPLIT:-val}; [[ $SPLIT == test ]] && O=$S/runs/diag-loc-v1/testtelr12-6fa59c3
E=$S/runs/diag-decoding-v1/source-replica-6fa59c3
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
  --split $sp --split-path $SPL --sample --seed 2027 --workers 4 --temperature 1.0 "${B[@]}" --edge-cost 4 --level-model 0.694 9.71 --level-alphas 0.4 0.55 0.7 0.85 1.0 ${LIMIT:+--limit $LIMIT}
