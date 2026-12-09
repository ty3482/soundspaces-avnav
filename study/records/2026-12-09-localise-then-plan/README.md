# Localise-then-plan final evaluations (2026-12-09)

Evaluation-only runs (no training) whose numbers enter README Sections 1-2 and the Dec 10 talk.
Per-seed SPL/SR of every split, the checkpoint path and SHA-256 per arm, and the planner record
written by `study/evaluate.py` are in `results.json` (from `runs/diag-loc-v1/<group>/<arm>/<split>/metrics.json`).

| Group (scratch `runs/diag-loc-v1/`) | Script | Code snapshot (`runs/diag-decoding-v1/`) | Slurm jobs (V100, 1 GPU, 5 CPU, 48G) |
| --- | --- | --- | --- |
| `final-83a74d4` MP3D: none / belief (d0.85 r0.3 h3 e20); valH valU testH testU | `scripts/final-83a74d4.sh` | `source-mp3d-83a74d4` | 30740690 (gpu-0003), 30740691 (gn-0020), 30740692 (gpu-0005) |
| `final-replica-83a74d4` Replica v1: none / belief (h1 gate 0.5) | `scripts/final-replica-83a74d4.sh` | `source-replica-83a74d4` | 30741270 (gpu-0006), 30741271 (gn-0018), 30741272 (gpu-0004) |
| `final-replica2-522cb28` Replica v2 (adopted): comb = h0.5, gate 0.5, robust likelihood, aux heads of the other seeds; testH testU | `scripts/final-replica2-522cb28.sh` | `source-replica-522cb28` | 30754584-86 (gn-0002) |
| `final-tel` telephone (published "heard") test, both datasets, none / final config | `scripts/final-tel.sh` | MP3D `source-mp3d-83a74d4`, Replica `source-replica-522cb28` | 30755120 (gn-0008), 30755121 (gn-0005), 30755122 (gpu-0005), 30755123 (gpu-0005), 30755124 (gn-0005), 30755125 (gn-0002) |
| demo rollouts (talk video) | `scripts/demo-cases-v3.sh` | worktree `worktrees/demo-b8a277d` | 30755094 (gn-0002) |

- Commits and trees: `commits.txt` (83a74d4, 522cb28, b8a277d; all reachable in this repository).
  Snapshot manifest SHA-256 (sha256 of `<snapshot>.sha256`): source-mp3d-83a74d4 and
  source-replica-83a74d4 `8b1c308a…118b99`, source-replica-522cb28 `a36cc2c4…7387e8`; each
  script runs `sha256sum -c` against its manifest before evaluating.
- Environment: `study/runtime.sh` -> `/gpfs/scratch/th3482/projects/soundspaces_avnav/envs/habitat017-pytorch241-v1`
  (exact versions: `reports/v1.0.0/reproduction/shared-environment/conda-explicit.txt`, `pip-freeze.txt` in the env).
- Checkpoints: aux1 training runs `runs/mp3d-5m-v1/mp3d_bin_gru2_map_ent02_aux1-{101,202,303}` and
  `runs/v100-5m-v1/bin_gru2_map_aux1-{101,202,303}` (best.pth chosen on in-run validation); each run
  directory keeps its own recipe, source snapshot, command, device and segment records.
- Protocol: sampled actions at temperature 1, evaluation seed 2027, 4 workers, all episodes of each split
  (1,000 per test split). Configurations fixed on validation before any test run; each test run once.
- Selection count: MP3D configuration chosen among about 20 validation settings; Replica v1 among 6,
  Replica v2 = 10th Replica candidate (pre-registered rule: pooled valH+valU episode-paired CI > 0).
- Heard protocol: published "heard" = telephone (`test_telephone`, group `final-tel`); `testH` in the
  other groups is the multi-sound heard split and is not compared with published heard numbers.
