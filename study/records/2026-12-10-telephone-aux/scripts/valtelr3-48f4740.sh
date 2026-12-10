#!/usr/bin/env bash
# Replica heard (telephone) ROUND 3 (commit 48f4740). Base = selected tel-aux comb (val 82.9, test 87.3).
# Pre-registered single candidate (TASK_STATE 2026-12-10, round 3):
#   hetero = comb + the 3 multi-sound aux heads (v100-5m-v1 bin_gru2_map_aux1-{101,202,303}/best.pth) as extra
#            belief members (--aux-hetero), their distances scaled by k=1.65 (fitted earlier on val_telephone
#            for the multi-sound models; not re-tuned). Motivation: on val apartment_2 the tel heads' median
#            bearing error is 74.6 deg vs 48.6 deg for the multi-sound heads (different trajectories).
# Rule: adopt iff its episode-paired bootstrap 95% CI vs comb (pooled over seeds) has lower bound > 0; then test once.
# Usage: valtelr3-48f4740.sh <seed>. SPLIT=test for the test run; LIMIT=n for smoke (separate dir). Re-entrant.
set -euo pipefail
S=/gpfs/scratch/th3482/projects/soundspaces_avnav; s=$1; a=hetero; O=$S/runs/diag-loc-v1/valtelr3-48f4740
SPLIT=${SPLIT:-val}; [[ $SPLIT == test ]] && O=$S/runs/diag-loc-v1/testtelr3-48f4740
L=(); [[ -n ${LIMIT:-} ]] && { O=$O-smoke; L=(--limit $LIMIT); }
E=$S/runs/diag-decoding-v1/source-replica-48f4740
R=$S/runs/tel-5m-v2/tel_cnnbin_gru2_map_aux1; V=tel_cnnbin_gru2_map_aux1; c=$R-$s/best.pth
M=$S/runs/v100-5m-v1/bin_gru2_map_aux1
C=$S/data/observations-habitat017-v1; SPL=$S/data/replica-v1/datasets/audionav/replica/v1/${SPLIT}_telephone/${SPLIT}_telephone.json.gz
others=(); for t in 101 202 303; do [[ $t == $s ]] || others+=($R-$t/best.pth); done
B=(--planner belief --obstacle-radius 0.3 --stop-gate 0.5 --belief-decay 0.85 --handover 0.5 --belief-robust --aux-members ${others[@]})
X=(--aux-hetero bin_gru2_map_aux1 1.65 $M-101/best.pth $M-202/best.pth $M-303/best.pth)
sp=valT; [[ $SPLIT == test ]] && sp=testT
cd $E && sha256sum -c --quiet $E.sha256
name=traux1-$s-$a; [[ -f $O/$name/$sp/metrics.json ]] && exit 0
mkdir -p $O/$name; sha256sum $c $M-101/best.pth $M-202/best.pth $M-303/best.pth > $O/$name/checkpoint.sha256
AVNAV_RUNTIME_HOME=$O/runtime-home-$s-$a HF_MODULES_CACHE=$O/hf-modules-$s-$a bash study/runtime.sh study.evaluate \
  --cache $C --out $O/$name/$sp --variant $V --checkpoint $c \
  --split $sp --split-path $SPL --sample --seed 2027 --workers 4 --temperature 1.0 "${B[@]}" "${X[@]}" "${L[@]}"
