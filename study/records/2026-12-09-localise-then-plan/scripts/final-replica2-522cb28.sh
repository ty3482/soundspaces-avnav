#!/usr/bin/env bash
# FINAL Replica v2 (adopted 2026-12-09 from rep7 on val: pooled +1.44 [+0.66,+2.28], valH +2.10, valU +0.79; candidate #10 of
# the Replica-val search after the v1 final): aux1 Replica final best.pth of one seed acting; belief decay 0.85, obstacle radius
# 0.3, handover 0.5, aux stop gate 0.5, --belief-robust, --aux-members = the other two seeds' best.pth. T=1 sampled protocol,
# test paired heard / unheard, run ONCE per seed. Controls: final-replica-83a74d4 (none, belief v1). Usage: final-replica2-522cb28.sh <seed>
set -euo pipefail
S=/gpfs/scratch/th3482/projects/soundspaces_avnav; O=$S/runs/diag-loc-v1/final-replica2-522cb28; E=$S/runs/diag-decoding-v1/source-replica-522cb28
s=$1; c=$S/runs/v100-5m-v1/bin_gru2_map_aux1-$s/best.pth
others=(); for t in 101 202 303; do [[ $t == $s ]] || others+=($S/runs/v100-5m-v1/bin_gru2_map_aux1-$t/best.pth); done
cd $E && sha256sum -c --quiet $E.sha256
T=$S/runs/diag-decoding-v1/source-replica-83a74d4/splits/LATEST
for pair in "testH $T/test_paired_heard.json.gz" "testU $T/test_paired_unheard.json.gz"; do
  set -- $pair; L=$1; SPL=$2
  [[ -f $O/raux1-$s-comb/$L/metrics.json ]] && continue
  mkdir -p $O/raux1-$s-comb; sha256sum $c ${others[@]} > $O/raux1-$s-comb/checkpoint.sha256
  AVNAV_RUNTIME_HOME=$O/runtime-home-$s HF_MODULES_CACHE=$O/hf-modules-$s bash study/runtime.sh study.evaluate \
   --cache $S/data/observations-habitat017-v1 --out $O/raux1-$s-comb/$L --variant bin_gru2_map_aux1 --checkpoint $c \
   --split $L --split-path $SPL --sample --seed 2027 --workers 4 --temperature 1.0 \
   --planner belief --obstacle-radius 0.3 --stop-gate 0.5 --belief-decay 0.85 --handover 0.5 --belief-robust --aux-members ${others[@]}
done
