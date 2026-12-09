#!/usr/bin/env bash
#SBATCH -J demo-cases-v3
#SBATCH -p gpu4_dev,gpu8_dev
#SBATCH --gres=gpu:v100:1
#SBATCH -c 4
#SBATCH --mem=40G
#SBATCH -t 03:00:00
#SBATCH -o /gpfs/scratch/th3482/projects/soundspaces_avnav/runs/demo-cases-v3/slurm-%j.log
# Talk demo v3 (2026-12-09): ours = localise-then-plan agent, Replica FINAL v2 config (aux1 Replica seed 101 acting, belief decay 0.85,
# obstacle radius 0.3, handover 0.5, aux stop gate 0.5, robust likelihood, aux heads of seeds 202/303) vs AV-Nav retrained (baseline-101),
# 16 episodes drawn (--pick-seed 0) from the test_paired_unheard episodes that the formal tests scored as reached by ours and failed by AV-Nav.
set -euo pipefail
cd /gpfs/scratch/th3482/projects/soundspaces_avnav/worktrees/demo-b8a277d
export AVNAV_RUNTIME_HOME=/gpfs/scratch/th3482/projects/soundspaces_avnav/runs/demo-cases-v3/runtime-home HF_MODULES_CACHE=/gpfs/scratch/th3482/projects/soundspaces_avnav/runs/demo-cases-v3/hf-modules
nvidia-smi --query-gpu=name --format=csv,noheader
bash study/runtime.sh study.demo_cases rollout --out /gpfs/scratch/th3482/projects/soundspaces_avnav/runs/demo-cases-v3/rollouts \
  --cache /gpfs/scratch/th3482/projects/soundspaces_avnav/data/observations-habitat017-v1 --split-path splits/LATEST/test_paired_unheard.json.gz \
  --policy ours=/gpfs/scratch/th3482/projects/soundspaces_avnav/runs/v100-5m-v1/bin_gru2_map_aux1-101 --policy avnav=/gpfs/scratch/th3482/projects/soundspaces_avnav/runs/screen-5m-v1/baseline-101 \
  --planner ours '{"handover": 0.5, "stop_gate": 0.5, "decay": 0.85, "obstacle_radius": 0.3, "robust": true, "aux_members": ["/gpfs/scratch/th3482/projects/soundspaces_avnav/runs/v100-5m-v1/bin_gru2_map_aux1-202/best.pth", "/gpfs/scratch/th3482/projects/soundspaces_avnav/runs/v100-5m-v1/bin_gru2_map_aux1-303/best.pth"]}' \
  --count 16 --pick-seed 0 --contrast /gpfs/scratch/th3482/projects/soundspaces_avnav/runs/diag-loc-v1/final-replica2-522cb28/raux1-101-comb/testU/metrics.json /gpfs/scratch/th3482/projects/soundspaces_avnav/runs/screen-5m-v1/baseline-101/test-sampled-unheard/metrics.json
touch /gpfs/scratch/th3482/projects/soundspaces_avnav/runs/demo-cases-v3/.COMPLETE
