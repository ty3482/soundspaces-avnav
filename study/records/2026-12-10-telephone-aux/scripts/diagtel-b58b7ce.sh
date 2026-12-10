#!/usr/bin/env bash
# EXPLORATORY diagnostic (val only, never tested, not a candidate): where does the Replica telephone comb
# agent lose SPL? Privileged ceilings on val_telephone with the telephone aux models (best.pth):
#   true   = planner towards the TRUE source (else as comb: obstacle r0.3, handover 0.5, aux STOP gate 0.5)
#   truegr = true source + planning on the simulator's navigation graph (map-perfect)
# Usage: diagtel-b58b7ce.sh <seed>. Re-entrant. Commit b58b7ce snapshot.
set -euo pipefail
S=/gpfs/scratch/th3482/projects/soundspaces_avnav; s=$1; O=$S/runs/diag-loc-v1/diagtel-b58b7ce
E=$S/runs/diag-decoding-v1/source-replica-b58b7ce
R=$S/runs/tel-5m-v2/tel_cnnbin_gru2_map_aux1; V=tel_cnnbin_gru2_map_aux1; c=$R-$s/best.pth
C=$S/data/observations-habitat017-v1; SPL=$S/data/replica-v1/datasets/audionav/replica/v1/val_telephone/val_telephone.json.gz
cd $E && sha256sum -c --quiet $E.sha256
ev(){ name=$1; shift
  [[ -f $O/$name/valT/metrics.json ]] && return 0
  mkdir -p $O/$name; sha256sum $c > $O/$name/checkpoint.sha256
  AVNAV_RUNTIME_HOME=$O/runtime-home-$s HF_MODULES_CACHE=$O/hf-modules-$s bash study/runtime.sh study.evaluate \
   --cache $C --out $O/$name/valT --variant $V --checkpoint $c \
   --split valT --split-path $SPL --sample --seed 2027 --workers 4 --temperature 1.0 "$@"; }
ev traux1-$s-true --planner true --obstacle-radius 0.3 --stop-gate 0.5 --belief-decay 0.85 --handover 0.5
ev traux1-$s-truegr --planner true --planner-graph --obstacle-radius 0.3 --stop-gate 0.5 --belief-decay 0.85 --handover 0.5
