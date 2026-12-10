#!/usr/bin/env bash
# PRIVILEGED diagnostic (val only, not a candidate): would a path-bearing goal head help? Round-11 config, seed 101, with
# --far-path-sim N: while the belief target is > 6 m away, steer to the true shortest-path point 4 m ahead with N(0, N deg)
# bearing noise. N=45 = offline path-head error beyond 6 m in apartment_2 (2026-12-09 locpath gate); N=0 = noiseless ceiling.
# Pre-registered: train a path-bearing head only if N=45 beats the round-11 config with paired CI lower > 0.
# Usage: farpath-c8844d9.sh <N> ; LIMIT=n -> smoke dir.
set -euo pipefail
S=/gpfs/scratch/th3482/projects/soundspaces_avnav; s=101; N=$1; O=$S/runs/diag-loc-v1/farpath-c8844d9
[[ -n ${LIMIT:-} ]] && O=$O-smoke
E=$S/runs/diag-decoding-v1/source-replica-c8844d9
R=$S/runs/tel-5m-v2/tel_cnnbin_gru2_map_aux1; V=tel_cnnbin_gru2_map_aux1; c=$R-$s/best.pth
C=$S/data/observations-habitat017-v1; SPL=$S/data/replica-v1/datasets/audionav/replica/v1/val_telephone/val_telephone.json.gz
others=(); for t in 101 202 303; do [[ $t == $s ]] || others+=($R-$t/best.pth); done
B=(--planner belief --obstacle-radius 0.3 --stop-gate 0.5 --belief-decay 0.85 --handover 0.5 --belief-robust --aux-members ${others[@]} --edge-cost 4 --level-model 0.694 9.71)
cd $E && sha256sum -c --quiet $E.sha256
name=traux1-$s-far$N; [[ -f $O/$name/valT/metrics.json ]] && exit 0; mkdir -p $O/$name
AVNAV_RUNTIME_HOME=$O/runtime-home-$N HF_MODULES_CACHE=$O/hf-modules-$N bash study/runtime.sh study.evaluate \
  --cache $C --out $O/$name/valT --variant $V --checkpoint $c --split valT --split-path $SPL --sample --seed 2027 --workers 4 \
  --temperature 1.0 "${B[@]}" --far-path-sim $N ${LIMIT:+--limit $LIMIT}
