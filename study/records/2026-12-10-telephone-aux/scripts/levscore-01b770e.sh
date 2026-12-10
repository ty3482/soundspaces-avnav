#!/usr/bin/env bash
# Level sigma fit on TRAINING scenes (diagnostic): round-11 config (comb + edge4 + --level-model 0.694 9.71), seed 101, on the
# 360-episode train_telephone subset, recording per step log p(true source cell) under the full belief for several sigmas.
# Pre-registered: sigma* = argmax mean log score; a new candidate only if sigma* is outside [7, 13].
set -euo pipefail
S=/gpfs/scratch/th3482/projects/soundspaces_avnav; s=101; O=$S/runs/level-v1/levscore-01b770e
E=$S/runs/diag-decoding-v1/source-replica-01b770e
R=$S/runs/tel-5m-v2/tel_cnnbin_gru2_map_aux1; V=tel_cnnbin_gru2_map_aux1; c=$R-$s/best.pth
C=$S/data/observations-habitat017-v1; SPL=$S/runs/level-v1/train_telephone_sub360.json.gz
others=(); for t in 101 202 303; do [[ $t == $s ]] || others+=($R-$t/best.pth); done
B=(--planner belief --obstacle-radius 0.3 --stop-gate 0.5 --belief-decay 0.85 --handover 0.5 --belief-robust --aux-members ${others[@]} --edge-cost 4 --level-model 0.694 9.71)
cd $E && sha256sum -c --quiet $E.sha256
[[ -f $O/trainT/metrics.json ]] && exit 0; mkdir -p $O
AVNAV_RUNTIME_HOME=$O/runtime-home HF_MODULES_CACHE=$O/hf-modules bash study/runtime.sh study.evaluate \
  --cache $C --out $O/trainT --variant $V --checkpoint $c --split trainT --split-path $SPL --sample --seed 2027 --workers 4 \
  --temperature 1.0 "${B[@]}" --level-score 0 3 4 5 6 8 10 13 16 20 30
