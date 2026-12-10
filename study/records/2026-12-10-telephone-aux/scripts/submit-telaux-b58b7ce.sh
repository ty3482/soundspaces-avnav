#!/bin/bash
# Telephone (heard) aux variants (commit b58b7ce), 3 seeds x 5M steps each, same flags as the telephone controls
# (tel-5m-v2: tel_cnnbin_gru2_map / mp3d_tel_cnnbin_gru2_map_ent02) plus aux goal loss w=1. Purpose: aux head that knows
# the telephone's loudness-distance relation for the localise-then-plan agent on the heard task. Runs after smoke 30756021 (r2; first smoke failed: sparse worktree).
set -euo pipefail
export PATH=/cm/shared/apps/slurm/current/bin:$PATH
S=/gpfs/scratch/th3482/projects/soundspaces_avnav; C=b58b7ce; root=tel-5m-v2
P="-p gpu4_medium,gpu4_long,gpu8_medium,gpu8_long --gres=gpu:v100:1 --cpus-per-task=5 --mem=48G --time=1-12:00:00 --dependency=afterok:30756021"
for pair in "tel_cnnbin_gru2_map_aux1:$S/worktrees/aux-$C" "mp3d_tel_cnnbin_gru2_map_ent02_aux1:$S/worktrees/auxm-$C"; do
  v=${pair%%:*}; W=${pair#*:}; ids=""
  for s in 101 202 303; do
    j=$(sbatch --parsable $P -J e-${v}_$s -o $S/runs/$root/logs/lanes-${v}_$s-%j.log $W/study/lanes.sh $W $S/runs/$root 5000000 $v:$s --val-sample --keep-val-weights --eval-sharding episode)
    ids="$ids:$j"; echo "v100 lanes $v:$s -> $j (commit $C, 5M, aux goal loss w=1, telephone)" >> $S/runs/$root/jobs.txt
  done
  echo "$v $ids" >> $S/runs/$root/variant-jobs.txt; echo "train $v $ids"
done
