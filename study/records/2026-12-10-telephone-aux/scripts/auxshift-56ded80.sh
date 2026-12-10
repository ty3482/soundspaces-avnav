#!/usr/bin/env bash
# Diagnostic (val only, not a candidate): is the aux goal head worse on planner-driven trajectories than on the
# policy's own? Seed 101, val_telephone, --aux-diag; arm none (policy alone) vs edge4 (comb + edge cost 4, the adopted config).
# Usage: auxshift-56ded80.sh <none|edge4>. Snapshot 56ded80 (planner code identical to 011745f for these flags).
set -euo pipefail
S=/gpfs/scratch/th3482/projects/soundspaces_avnav; s=101; a=$1; O=$S/runs/diag-loc-v1/auxshift-56ded80
E=$S/runs/diag-decoding-v1/source-replica-56ded80
R=$S/runs/tel-5m-v2/tel_cnnbin_gru2_map_aux1; V=tel_cnnbin_gru2_map_aux1; c=$R-$s/best.pth
C=$S/data/observations-habitat017-v1; SPL=$S/data/replica-v1/datasets/audionav/replica/v1/val_telephone/val_telephone.json.gz
others=(); for t in 101 202 303; do [[ $t == $s ]] || others+=($R-$t/best.pth); done
A=(); [[ $a == edge4 ]] && A=(--planner belief --obstacle-radius 0.3 --stop-gate 0.5 --belief-decay 0.85 --handover 0.5 --belief-robust --aux-members ${others[@]} --edge-cost 4)
cd $E && sha256sum -c --quiet $E.sha256
name=traux1-$s-$a; [[ -f $O/$name/valT/metrics.json ]] && exit 0; mkdir -p $O/$name
AVNAV_RUNTIME_HOME=$O/runtime-home-$a HF_MODULES_CACHE=$O/hf-modules-$a bash study/runtime.sh study.evaluate \
  --cache $C --out $O/$name/valT --variant $V --checkpoint $c \
  --split valT --split-path $SPL --sample --seed 2027 --workers 4 --temperature 1.0 --aux-diag "${A[@]}"
