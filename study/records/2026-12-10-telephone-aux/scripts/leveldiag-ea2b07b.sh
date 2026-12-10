#!/usr/bin/env bash
# Level-evidence step 0 (diagnostic, not a candidate): comb + edge4 (adopted Replica heard config, seed 101) with per-step level
# traces. Usage: leveldiag-ea2b07b.sh <train|val> [ALPHA SIGMA]. train = 360 train_telephone episodes (40/scene, rng 0;
# train_telephone_sub360.json.gz) for fitting the level model; val = val_telephone for the offline gate.
# With ALPHA SIGMA: same run with --level-model (val gate / candidate smoke only).
set -euo pipefail
S=/gpfs/scratch/th3482/projects/soundspaces_avnav; s=101; which=$1; O=$S/runs/level-v1/leveldiag-ea2b07b
E=$S/runs/diag-decoding-v1/source-replica-ea2b07b
R=$S/runs/tel-5m-v2/tel_cnnbin_gru2_map_aux1; V=tel_cnnbin_gru2_map_aux1; c=$R-$s/best.pth
C=$S/data/observations-habitat017-v1
if [[ $which == train ]]; then SPL=$S/runs/level-v1/train_telephone_sub360.json.gz; sp=trainT
else SPL=$S/data/replica-v1/datasets/audionav/replica/v1/val_telephone/val_telephone.json.gz; sp=valT; fi
others=(); for t in 101 202 303; do [[ $t == $s ]] || others+=($R-$t/best.pth); done
B=(--planner belief --obstacle-radius 0.3 --stop-gate 0.5 --belief-decay 0.85 --handover 0.5 --belief-robust --aux-members ${others[@]} --edge-cost 4)
name=$which-edge4; [[ $# -ge 3 ]] && { B+=(--level-model $2 $3); name=$which-edge4-lev$2-$3; }
cd $E && sha256sum -c --quiet $E.sha256
[[ -f $O/$name/$sp/metrics.json ]] && exit 0; mkdir -p $O/$name
AVNAV_RUNTIME_HOME=$O/runtime-home-$name HF_MODULES_CACHE=$O/hf-modules-$name bash study/runtime.sh study.evaluate \
  --cache $C --out $O/$name/$sp --variant $V --checkpoint $c \
  --split $sp --split-path $SPL --sample --seed 2027 --workers 4 --temperature 1.0 "${B[@]}"
