#!/usr/bin/env bash
# PRIVILEGED diagnostic (val only): does the existing goal head's bearing follow the walkable-path direction rather than the
# straight line at far range? Round-11 config, seed 101, --aux-diag --log-path. Pre-registered gate for a geodesic-aware
# belief likelihood: apartment_2, true distance >= 6 m, median |bearing - path4m direction| <= 0.6 x median |bearing - straight|.
set -euo pipefail
S=/gpfs/scratch/th3482/projects/soundspaces_avnav; s=101; O=$S/runs/diag-loc-v1/pathalign-cb758ad
E=$S/runs/diag-decoding-v1/source-replica-cb758ad
R=$S/runs/tel-5m-v2/tel_cnnbin_gru2_map_aux1; V=tel_cnnbin_gru2_map_aux1; c=$R-$s/best.pth
C=$S/data/observations-habitat017-v1; SPL=$S/data/replica-v1/datasets/audionav/replica/v1/val_telephone/val_telephone.json.gz
others=(); for t in 101 202 303; do [[ $t == $s ]] || others+=($R-$t/best.pth); done
B=(--planner belief --obstacle-radius 0.3 --stop-gate 0.5 --belief-decay 0.85 --handover 0.5 --belief-robust --aux-members ${others[@]} --edge-cost 4 --level-model 0.694 9.71)
cd $E && sha256sum -c --quiet $E.sha256
[[ -n ${LIMIT:-} ]] && O=$O-smoke
[[ -f $O/valT/metrics.json ]] && exit 0; mkdir -p $O
AVNAV_RUNTIME_HOME=$O/runtime-home HF_MODULES_CACHE=$O/hf-modules bash study/runtime.sh study.evaluate \
  --cache $C --out $O/valT --variant $V --checkpoint $c --split valT --split-path $SPL --sample --seed 2027 --workers 4 \
  --temperature 1.0 "${B[@]}" --aux-diag --log-path ${LIMIT:+--limit $LIMIT}
