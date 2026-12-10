# The ablation ladder, step by step in the code

This page maps every row of the talk's ablation slide (and README Section 2, "Never-heard sounds") to the
code that implements it, the variant name that switches it on, and the exact commands and run records
behind the number. Line numbers refer to the commit that added this page; function and class names are
given as well, so they can be found after later edits.

Numbers are test SPL (%) on unheard sounds, sampled actions at temperature 1, `best.pth` chosen on
validation, mean over seeds (Replica 5 seeds for the first four rows, 3 after; MP3D 3 seeds). They are
computed from the per-episode result files by [`study/final_table.py`](final_table.py) (`LADDERS["unheard"]`,
line 106); the slide figure is drawn from the same function by [`presentation/make_figures.py`](../presentation/make_figures.py).

| Step (slide label) | Variant (Replica / MP3D) | Replica | MP3D |
| --- | --- | ---: | ---: |
| 0 AV-Nav (retrained) | `baseline` / `mp3d_baseline` | 42.6 | 23.2 |
| 1 + two-ear cues | `aud_binaural` / `mp3d_aud_binaural` | 59.9 | 36.6 |
| 2 + map & bigger memory | `bin_gru2_map` / `mp3d_bin_gru2_map` | 72.4 | 50.0 |
| 3 + less random policy | `bin_gru2_map` (unchanged) / `mp3d_bin_gru2_map_ent02` | 72.4 | 65.3 |
| 4 + goal head | `bin_gru2_map_aux1` / `mp3d_bin_gru2_map_ent02_aux1` | 78.1 | 65.2 |
| 5 + localise & plan | same checkpoints, `study.evaluate --planner belief ...` | 90.2 | 78.1 |

The headings below give differences of the shown means (e.g. goal head +5.7, localise & plan +12.2 on Replica); README Section 2
gives seed-paired differences over the common seeds (+6.4, then +11.9 and +0.3 for the wall edges), which is why the two differ slightly.

Steps 0–4 change the **trained policy** (a variant name in [`study/configuration.py`](configuration.py));
step 5 changes only **how the trained policy is used at test time** (flags of [`study/evaluate.py`](evaluate.py)),
so steps 4 and 5 use the same checkpoints. On Replica, step 5 on the slide already includes the wall-edge
planner cost (README row "+ wall edges", 89.9 → 90.2, +0.3); MP3D has no such row.

## How a variant becomes a model

1. A variant is a key in `SCHEMES` (four on/off switches inherited from the first study: vision, audio,
   memory, imitation; all four are off in every ladder variant) and `EXTRAS` (a dict of options) in
   [`study/configuration.py`](configuration.py). Later variants are built by copying a parent's dict and
   adding one key, so the difference between two rows is visible in one line.
2. [`study/train.py`](train.py) `train()` (line 260) reads `extras(variant)`: options named in `ARCH_OPTIONS`
   go to the network, `entropy_coef` (and other PPO keys) overwrite `config.RL.PPO` (line 268), and
   `aux_goal` adds the auxiliary loss (line 277).
3. [`study/policy.py`](policy.py) `make_policy()` (line 293) builds the network. With no option set it is the
   unchanged upstream AV-Nav network; otherwise `SwappedNet` (line 218) assembles the encoders named by the options.
4. Everything else (PPO hyper-parameters, reward, actions forward / left / right / stop) is the upstream
   SoundSpaces v0.1.2 recipe (`ss_baselines/av_nav/config/audionav/{replica,mp3d}/train_telephone/audiogoal_depth.yaml`,
   loaded by `replica_config()` in `configuration.py`, line 114). Common to all rows: RGB + depth cameras
   (128×128, line 138), the `train_multiple` split, 5M environment steps with 5 parallel environments.

Training command (one line per run; each run copies a read-only code snapshot and writes `recipe.json`,
`git-revision.txt`, the batch script and the asset hashes next to its checkpoints):

```bash
study/lanes.sh <worktree> <runs-dir> 5000000 "<variant>:<seed> <variant>:<seed>" \
  --val-sample --keep-val-weights --eval-sharding episode
```

## Step 0 — AV-Nav, retrained by us

* Variant `baseline` (`SCHEMES["baseline"] = (False, False, False, False)`, no `EXTRAS`), so `make_policy()`
  returns the upstream `AudioNavBaselinePolicy` (`ss_baselines/av_nav/ppo/policy.py`, class `AudioNavBaselineNet`, line 136):
  * vision: `VisualCNN` over RGB + depth (`ss_baselines/av_nav/models/visual_cnn.py`);
  * audio: `AudioCNN` over the binaural spectrogram (2 channels, one per ear);
  * memory: one-layer GRU (`RNNStateEncoder`), hidden size 512; actor and critic heads on its output.
* PPO entropy coefficient 0.20 (upstream yaml, line 17).
* Runs: Replica `runs/screen-5m-v1/baseline-<seed>` (seeds 101–505, commit 9a5307e, A100), MP3D
  `runs/mp3d-5m-v1/mp3d_baseline-<seed>` (101/202/303, commit 02198c7).

## Step 1 — two-ear cues (`aud_binaural`, +17.3 / +13.4)

* `EXTRAS["aud_binaural"] = {"audio_binaural": True}` (`configuration.py` line 214).
* What changes: the spectrogram CNN is replaced by hand-computed **interaural cues** and a small MLP.
  * [`study/features.py`](features.py) `BinauralCues` (line 75): from the two-ear waveform, for 24
    log-spaced frequency bands between 100 Hz and 16 kHz, the level difference between the ears (ILD),
    its spread over time frames, the interaural coherence, and cos/sin of the phase difference
    (5 × 24 = 120 numbers per step). Ratios between the ears cancel what the sound is (its loudness and
    spectrum), so the cues mean the same thing for sounds never heard in training.
  * [`study/policy.py`](policy.py) `BinauralMLP` (line 166): 120 → 256 → 512 with ReLU; it takes the
    place of the audio CNN in `SwappedNet` (line 237). Vision and the one-layer GRU are unchanged.
  * `waveform_mode()` (`configuration.py` line 90) makes the environment deliver the waveform
    (`AUDIOGOAL_SENSOR`) instead of the spectrogram.
* Runs: Replica `runs/v100-5m-v1/aud_binaural-<seed>` (commit 63928e4, V100), MP3D `runs/mp3d-5m-v1/mp3d_aud_binaural-<seed>`.

## Step 2 — a map and a bigger memory (`bin_gru2_map`, +12.4 / +13.4)

* `EXTRAS["bin_gru2"] = {"audio_binaural": True, "gru_layers": 2}` and
  `EXTRAS["bin_gru2_map"] = {**EXTRAS["bin_gru2"], "spatial_map": True}` (`configuration.py` lines 242, 280).
* `gru_layers: 2`: the GRU gets a second layer (`SwappedNet`, line 250).
* `spatial_map: True`: a 3 × 31 × 31 egocentric map is added to the observations and read by a CNN.
  * Built in [`study/spatial_map.py`](spatial_map.py) `SpatialMapMixin` (line 70; the module docstring
    defines it): cells of the navigation grid (Replica 0.5 m, MP3D 1 m) around the agent, rotated so the
    agent faces up. Channel 0 = how long the agent stayed in each cell, channel 1 = forward moves that were
    blocked, channel 2 = the sound level heard in that cell minus the level heard now. It uses only the
    agent's own position, heading and observations (no goal information).
  * Read by `MapCNN` (`policy.py` line 202): three conv layers → 512, concatenated with the audio and
    vision features before the GRU.
* Runs: Replica `runs/v100-5m-v1/bin_gru2_map-<seed>` (commit 1266bc8), MP3D `runs/mp3d-5m-v1/mp3d_bin_gru2_map-<seed>` (commit 02198c7).

## Step 3 — a less random policy (`mp3d_bin_gru2_map_ent02`, MP3D +15.3; Replica unchanged)

* `EXTRAS["mp3d_bin_gru2_map_ent02"] = {**EXTRAS["mp3d_bin_gru2_map"], "entropy_coef": 0.02}` (`configuration.py` line 360).
* The PPO entropy bonus rewards random actions; upstream uses 0.20. Because evaluation samples actions,
  a policy trained with a smaller bonus wastes fewer steps. `train()` writes the value into
  `config.RL.PPO.entropy_coef` (`train.py` line 268); nothing else changes.
* Chosen on validation (3 seeds, 5M steps, sampled at T=1). MP3D: 0.20 → 47.3, 0.10 → 55.2, 0.05 → 59.7,
  0.02 → 62.0, 0.01 → 62.0; the tie was broken towards the larger coefficient (closer to the default), so 0.02.
  Replica: 0.10 was no better than 0.20 on validation (64.0 vs 63.7), so Replica keeps the default and the
  row repeats 72.4.
* Runs: MP3D `runs/mp3d-5m-v1/mp3d_bin_gru2_map_ent02-<seed>` (commit f601f55).

## Step 4 — a goal head (`*_aux1`, +5.7 / −0.1, within seed noise)

* `EXTRAS["bin_gru2_map_aux1"] = {**EXTRAS["bin_gru2_map"], "aux_goal": 1.0}` (line 552) and
  `mp3d_bin_gru2_map_ent02_aux1` (line 545).
* Network: `make_policy()` adds `policy.aux_goal_head = nn.Linear(512, 3)` on the GRU output (`policy.py` line 309).
  It predicts (log(1 + distance), cos bearing, sin bearing) of the sound source.
* Training: `AuxPPO` ([`study/train.py`](train.py) line 169). During PPO updates, the label comes from the
  simulator's point-goal sensor, added to the **training** environments only (`train.py` line 277); the loss is
  1.0 × squared error, back-propagated together with the PPO loss (`before_backward`, line 189). The policy never
  receives the label as input, and at test time there is no goal sensor.
* The policy still acts alone, so this row measures only the side effect of the extra loss (within noise on both
  datasets). The head matters in step 5.
* Runs: Replica `runs/v100-5m-v1/bin_gru2_map_aux1-<seed>` (commit 8061483), MP3D
  `runs/mp3d-5m-v1/mp3d_bin_gru2_map_ent02_aux1-<seed>` (commit d7cd714).

## Step 5 — localise & plan (+12.2 / +12.9), test time only

No retraining: [`study/evaluate.py`](evaluate.py) loads the step-4 checkpoint and, on every step, may replace the
policy's action by a planner's (`_planner_override`, line 405). README Section 2b describes the method; in the code:

1. **Localise.** [`study/localise.py`](localise.py) `BeliefGrid` (line 75) keeps a log-probability for every
   grid cell within 60 m of the start being the source. Each time the agent reaches a new (cell, heading),
   `update()` (line 103) adds the log-likelihood of the goal head's bearing and distance (`_add`, line 119;
   von Mises in bearing, Gaussian in log-distance) and multiplies the old evidence by 0.85. Bearings from
   different places triangulate the source; the estimate is the most likely cell (`estimate()`).
2. **Plan.** The agent's own map of the house is built from its depth images
   ([`study/spatial_map.py`](spatial_map.py) `_project_depth`, line 150: depth pixels back-projected to world
   cells; obstacle = points 0.25–1.5 m above the floor, free = floor points). [`study/waypoints.py`](waypoints.py)
   `_plan` (line 167) runs Dijkstra on it: a cell costs 1 if seen as floor or visited, 8 if depth saw an
   obstacle there, 1.5 if never seen (optimistic: unknown space is assumed passable; `OBSTACLE_COST, UNKNOWN_COST`,
   line 48). [`study/worker.py`](worker.py) `planner_action` (line 95) returns the
   first step (forward / left / right; the planner never stops).
3. **Hand over.** The planner acts only while the estimate is at least the handover radius away; nearer, the
   learned policy acts and decides when to stop (`_planner_override`, line 470).

Exact settings (all fixed on validation before the single test run; scripts in the repository):

| | Replica (`study/records/2026-12-10-telephone-aux/scripts/valedge-011745f.sh`, column `ru`, `SPLIT=test`) | MP3D (`study/records/2026-12-09-localise-then-plan/scripts/final-83a74d4.sh`) |
| --- | --- | --- |
| handover | 0.5 m | 3 m, and only after step 20 (`--engage-after 20`) |
| belief | decay 0.85; heavier-tailed likelihood per predicted-distance bin (`--belief-robust`, table `ROBUST_BY_PRED_L`, `localise.py` line 58); the goal heads of the other two seeds added as extra evidence (`--aux-members`) | decay 0.85; κ = 3, σ = 0.5 |
| map | obstacle radius 0.3 cell; `--edge-cost 4`: a move across an edge between two cells that depth saw blocked (and the agent never walked) costs 4 more (`waypoints.py` line 182, `spatial_map.depth_edges`) | obstacle radius 0.3 cell |
| STOP | blocked while the goal head predicts more than 0.5 m (`--stop-gate 0.5`, `choose_actions`, line 217) | policy's own STOP |

```bash
# Replica, one seed (101/202/303)
SPLIT=test study/records/2026-12-10-telephone-aux/scripts/valedge-011745f.sh ru 101
# MP3D, one seed
study/records/2026-12-09-localise-then-plan/scripts/final-83a74d4.sh 101
```

The agent uses its own position and heading (as AV-WaN's maps do), never the navigation mesh or the
source position. Each result file records the planner settings it ran with (`metrics.json`, key `"planner"`).

## What the slide does not show

Swaps that did not help (README Section 4) are variants in the same file, e.g. `vis_dino_patch`,
`vis_clip_patch224` (pretrained vision), `aud_tokens` / `aud_gram` (pretrained audio), `mem_gtrxl`,
`mem_tf512` (Transformer memory); `study/final_table.py` and README Section 4 give their numbers.
