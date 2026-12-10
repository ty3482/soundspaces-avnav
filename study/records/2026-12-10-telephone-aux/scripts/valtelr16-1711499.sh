#!/usr/bin/env bash
# NOTE: arm directory name is traux1-<seed>-edge4-lev under valtelr16-1711499 / testtelr16-1711499 (the a-prior is set by the root).
# Replica heard ROUND 16 (commit 1711499): candidate #19 = round-11 config + Gaussian prior on the episode source level a
# (mu 0.16 dB, tau 2.74 dB; runs/level-v1/fit_a_prior.py -> level_a_prior_train.json sha ea2213a7, train_telephone only, tau =
# raw spread over 360 training episodes, deliberately wide). Hypothesis: the round-11 level term profiles a out and so discards
# absolute level (distance) information; in training scenes a varies by only 2.7 dB over episodes. Rule: adopt iff pooled
# episode-paired bootstrap 95% CI vs the round-11 config (val_telephone, 3 seeds) lower bound > 0; then test once.
# Usage: valtelr16-1711499.sh <seed>; SPLIT=test for test. Re-entrant.
set -euo pipefail
S=/gpfs/scratch/th3482/projects/soundspaces_avnav; s=$1; a=edge4-lev; O=$S/runs/diag-loc-v1/valtelr16-1711499
SPLIT=${SPLIT:-val}; [[ $SPLIT == test ]] && O=$S/runs/diag-loc-v1/testtelr16-1711499
E=$S/runs/diag-decoding-v1/source-replica-1711499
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
  --split $sp --split-path $SPL --sample --seed 2027 --workers 4 --temperature 1.0 "${B[@]}" --edge-cost 4 --level-model 0.694 9.71 --level-a-prior 0.16 2.74 ${LIMIT:+--limit $LIMIT}
