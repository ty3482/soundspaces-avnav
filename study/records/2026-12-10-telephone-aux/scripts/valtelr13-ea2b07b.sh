#!/usr/bin/env bash
# Replica heard ROUND 13 (snapshot ea2b07b): level-evidence weight. Hypothesis: sigma 9.71 (AR(1) formula, training-scene fit)
# underweights the level cue where the goal heads fail (unseen layouts). sigma in {4, 6}; selection on val half A only (fixed
# split: sha256(scene|episode_id) even), confirmation on half B vs the round-11 config (sigma 9.71), CI lower > 0; then test once.
# Usage: valtelr13-ea2b07b.sh <seed> <sigma>; SPLIT=test for test. Re-entrant.
set -euo pipefail
S=/gpfs/scratch/th3482/projects/soundspaces_avnav; s=$1; sg=$2; a=edge4-lev-s$sg; O=$S/runs/diag-loc-v1/valtelr13-ea2b07b
SPLIT=${SPLIT:-val}; [[ $SPLIT == test ]] && O=$S/runs/diag-loc-v1/testtelr13-ea2b07b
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
  --split $sp --split-path $SPL --sample --seed 2027 --workers 4 --temperature 1.0 "${B[@]}" --edge-cost 4 --level-model 0.694 $sg ${LIMIT:+--limit $LIMIT}
