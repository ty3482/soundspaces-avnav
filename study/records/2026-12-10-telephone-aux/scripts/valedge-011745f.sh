#!/usr/bin/env bash
# ROUND 6 (commit 011745f): current localise-then-plan config of each other column + --edge-cost 4 (C chosen for Replica heard,
# not re-tuned). Columns: ru = Replica unheard (comb v2), mh = MP3D heard (tel-aux final), mu = MP3D unheard (aux1 belief).
# Rule per column: adopt iff pooled episode-paired bootstrap CI vs that column's val control has lower bound > 0; then test once.
# Usage: valedge-011745f.sh <ru|mh|mu> <seed>; SPLIT=test for the test run. Re-entrant.
set -euo pipefail
S=/gpfs/scratch/th3482/projects/soundspaces_avnav; col=$1; s=$2; SPLIT=${SPLIT:-val}
O=$S/runs/diag-loc-v1/${SPLIT}edge-011745f; DR=$S/data/replica-v1/datasets/audionav
case $col in
  ru) E=$S/runs/diag-decoding-v1/source-replica-011745f; V=bin_gru2_map_aux1; R=$S/runs/v100-5m-v1/bin_gru2_map_aux1
      C=$S/data/observations-habitat017-v1; tag=raux1; others=(); for t in 101 202 303; do [[ $t == $s ]] || others+=($R-$t/best.pth); done
      if [[ $SPLIT == val ]]; then L=valU; SPL=$DR/replica/v1/val_multiple_unheard/val_multiple_unheard.json.gz
      else L=testU; SPL=$S/runs/diag-decoding-v1/source-replica-83a74d4/splits/LATEST/test_paired_unheard.json.gz; fi
      B=(--planner belief --obstacle-radius 0.3 --stop-gate 0.5 --belief-decay 0.85 --handover 0.5 --belief-robust --aux-members ${others[@]}) ;;
  mh) E=$S/runs/diag-decoding-v1/source-mp3d-011745f; V=mp3d_tel_cnnbin_gru2_map_ent02_aux1; R=$S/runs/tel-5m-v2/$V
      C=$S/data/observations-habitat017-mp3d-v1; tag=taux1
      if [[ $SPLIT == val ]]; then L=valT; SPL=$DR/mp3d/v1/val_telephone/val_telephone.json.gz
      else L=testT; SPL=$DR/mp3d/v1/test_telephone/test_telephone.json.gz; fi
      B=(--planner belief --belief-decay 0.85 --obstacle-radius 0.3 --handover 3 --engage-after 20) ;;
  mu) E=$S/runs/diag-decoding-v1/source-mp3d-011745f; V=mp3d_bin_gru2_map_ent02_aux1; R=$S/runs/mp3d-5m-v1/$V
      C=$S/data/observations-habitat017-mp3d-v1; tag=aux1
      if [[ $SPLIT == val ]]; then L=valU; SPL=$DR/mp3d/v1/val_multiple_unheard/val_multiple_unheard.json.gz
      else L=testU; SPL=$DR/mp3d/v1/test_multiple_unheard/test_multiple_unheard.json.gz; fi
      B=(--planner belief --belief-decay 0.85 --obstacle-radius 0.3 --handover 3 --engage-after 20) ;;
  *) echo "unknown column $col"; exit 2 ;;
esac
c=$R-$s/best.pth
cd $E && sha256sum -c --quiet $E.sha256
name=$tag-$s-edge4; [[ -f $O/$name/$L/metrics.json ]] && exit 0
mkdir -p $O/$name; sha256sum $c > $O/$name/checkpoint.sha256
AVNAV_RUNTIME_HOME=$O/runtime-home-$col-$s HF_MODULES_CACHE=$O/hf-modules-$col-$s bash study/runtime.sh study.evaluate \
  --cache $C --out $O/$name/$L --variant $V --checkpoint $c \
  --split $L --split-path $SPL --sample --seed 2027 --workers 4 --temperature 1.0 "${B[@]}" --edge-cost 4
