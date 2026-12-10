#!/usr/bin/env bash
# ROUND 10 step A (exploratory, val only): TRUE-goal diagnostic (diagtel settings) edge 4 + --unknown-cost U, seed 101.
# Usage: unk-true-4ea6567.sh <U> [split-path] ; LIMIT=n -> smoke dir. Snapshot 4ea6567.
set -euo pipefail
S=/gpfs/scratch/th3482/projects/soundspaces_avnav; C_=$1; s=101; O=$S/runs/diag-path-v1/unk-true-4ea6567
SPL=${2:-$S/data/replica-v1/datasets/audionav/replica/v1/val_telephone/val_telephone.json.gz}
L=(); [[ -n ${LIMIT:-} ]] && { O=$O-smoke; L=(--limit $LIMIT --trace); }
E=$S/runs/diag-decoding-v1/source-replica-4ea6567
R=$S/runs/tel-5m-v2/tel_cnnbin_gru2_map_aux1; V=tel_cnnbin_gru2_map_aux1; c=$R-$s/best.pth
cd $E && sha256sum -c --quiet $E.sha256
name=true-e4-u$C_; [[ -f $O/$name/valT/metrics.json ]] && exit 0; mkdir -p $O/$name
AVNAV_RUNTIME_HOME=$O/runtime-home-$C_ HF_MODULES_CACHE=$O/hf-modules-$C_ bash study/runtime.sh study.evaluate \
  --cache $S/data/observations-habitat017-v1 --out $O/$name/valT --variant $V --checkpoint $c \
  --split valT --split-path $SPL --sample --seed 2027 --workers 4 --temperature 1.0 \
  --planner true --obstacle-radius 0.3 --stop-gate 0.5 --belief-decay 0.85 --handover 0.5 --edge-cost 4 --unknown-cost $C_ "${L[@]}"
