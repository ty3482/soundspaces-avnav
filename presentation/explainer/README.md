# Method explainer page (2026-12-10)

Source of the private Claude artifact "AudioGoal 方法详解" (https://claude.ai/artifact/Dne4aSVfSRYaJmepmU5b7g): a Chinese
walk-through of the submitted agent for the team (task, per-step inputs/outputs, network, losses, localise-then-plan,
results, what did not work, Q&A in Chinese and English).

- `index.html`: the page; it also loads `../demo.mp4` and `../demo-poster.png` (published next to it as `demo.mp4`, `demo-poster.png`).
- `w-binaural.js`: simplified head-model illustration of the binaural cues (not simulator data).
- `w-sandbox.js`: toy-house simulation of the controller (belief update, planner costs and handover as in the code; the goal head is simulated).
- `w-trace.js` + `trace/`: step-by-step player of 10 real Replica test episodes, final unheard configuration (seed 101 acting, heads of 202/303,
  edge cost 4). Recorded by `study.demo_cases rollout --internals` (commit 7ecee8a, Slurm job 30795440, script and pickles in
  `/gpfs/scratch/th3482/projects/soundspaces_avnav/runs/demo-trace-v1/`), converted by `tools/convert_trace.py`. Episodes were picked by
  rule from the formal test metrics of seed 101 (6 bent-route successes, 2 formal-test failures, 2 detours); the re-run samples actions, so
  outcomes can differ from the formal run (all 10 succeeded here). Exploratory illustration, not a formal result.
