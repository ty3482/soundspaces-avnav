# SoundSpaces AudioGoal: what actually limits the agent?

An agent must walk to an invisible sound source in a 3D house and stop on it (SoundSpaces AudioGoal, Replica and Matterport3D). We asked which part of the standard AV-Nav agent (RGB-D CNN + binaural-spectrogram CNN → GRU → PPO) limits it, and whether modern components (frozen DINOv2/CLIP, WavJEPA/GRAM audio, Transformer memory, imitation pretraining) help.

**Summary.** None of the proposed modern swaps beats the plain baseline once evaluation is fair. The real bottlenecks were **hearing that generalises to new sounds** and **spatial memory**. Fixing them gives the best published results on never-heard sounds on both datasets (Replica 72.4 vs. 63.3 SPL, Matterport3D 65.3 vs. 52.2). On the single known sound (telephone) we stay below the best map/waypoint methods; the remaining failures are long routes that bend around walls.

## 1. Comparison with published methods

Test SPL (0–100), success rate (SR, %) in brackets. "Heard" is the standard single-sound telephone task; "unheard" uses sounds never heard in training. Published numbers are copied from each paper's main table (depth setting), not re-run. Ours: upstream evaluation protocol (sampled actions, temperature 1), mean of 3 seeds (Replica unheard: 5), one model per column as in the papers.

| Method | Replica heard | Replica unheard | MP3D heard | MP3D unheard |
| --- | ---: | ---: | ---: | ---: |
| AV-Nav (Chen et al., ECCV 2020) | 74.4 (91.4) | 34.7 (50.9) | 54.3 (67.7) | 21.9 (33.5) |
| AV-WaN (Chen et al., ICLR 2021) | 86.6 (98.7) | 34.7 (52.8) | 72.3 (93.6) | 40.9 (56.7) |
| ORAN (Chen et al., ICCV 2023) | 84.2 (96.7) | 46.7 (60.9) | **73.7** (93.5) | 50.8 (59.4) |
| AGVP ([arXiv 2510.11760](https://arxiv.org/abs/2510.11760)) | 80.2 (94.6) | 46.8 (66.5) | 63.3 (90.2) | 41.2 (60.8) |
| ASGF-Nav ([arXiv 2604.02389](https://arxiv.org/abs/2604.02389)) | 82.7 (94.5) | 63.3 (76.5) | 59.1 (87.6) | 52.2 (66.4) |
| AV-WaN + BDATP ([arXiv 2604.05007](https://arxiv.org/abs/2604.05007)) | 79.2 (96.5) | 49.9 (70.7) | 66.4 (85.4) | 44.0 (65.4) |
| Samba ([arXiv 2607.13110](https://arxiv.org/abs/2607.13110)) | 78.3 (93.4) | 42.4 (72.8) | 73.3 (95.0) | 47.1 (68.0) |
| TDGP ([arXiv 2609.17421](https://arxiv.org/abs/2609.17421)) | **89.2** (98.7) | 41.7 (60.0) | 62.6 (73.7) | 36.1 (42.2) |
| AV-Nav, trained by us (5M steps) | 74.5 (93.1) | 42.6 (64.8) | 44.7 (68.6) | 23.2 (38.9) |
| **Ours** | 82.1 (98.7) | **72.4** (92.2) | 64.4 (79.8) | **65.3** (80.9) |

"Ours" = binaural cues + 2-layer GRU + spatial map; the heard (telephone) model also keeps the spectrogram CNN; PPO entropy chosen on validation per dataset (Replica 0.20, MP3D 0.02). Sanity check of our evaluation: the released AV-Nav checkpoints score 77.9 / 35.4 (Replica heard / unheard) and 54.6 (MP3D heard) here, close to the published 74.4 / 34.7 / 54.3.

## 2. What made the difference

Each row adds one change to the row above (test SPL, same protocol as Section 1; \* = 95% paired t-interval over seeds excludes 0). All numbers are generated from the per-episode result files by `study/final_table.py`. The Replica unheard baseline was trained on A100 GPUs with the same recipe; the other Replica unheard rows on V100 (binaural cues on A100 give +19.5\* over the same-GPU baseline).

**Never-heard sounds**

| Configuration | Replica | MP3D |
| --- | ---: | ---: |
| AV-Nav baseline (trained by us) | 42.6 | 23.2 |
| + binaural cues instead of the spectrogram CNN | 59.9 (+17.3\*) | 36.6 (+13.4\*) |
| + spatial map + 2-layer GRU | 72.4 (+12.4\*) | 50.0 (+13.4\*) |
| + entropy chosen on validation (MP3D 0.02; Replica keeps 0.20) | 72.4 | 65.3 (+15.3\*) |

**Heard (telephone)**

| Configuration | Replica | MP3D |
| --- | ---: | ---: |
| AV-Nav baseline (trained by us) | 74.5 | 44.7 |
| binaural cues + spatial map + 2-layer GRU | 71.2 | 50.9 (+6.2\*) |
| + spectrogram CNN kept alongside the cues | 82.1 (+10.9\*) | 56.0 (+5.2\*) |
| + entropy chosen on validation (MP3D 0.02; Replica keeps 0.20) | 82.1 | 64.4 (+8.4\*) |

- **Binaural cues**: per-band interaural level difference, coherence and phase difference computed from the waveform. They do not depend on what the sound is, so they transfer to new sounds; with one known sound, loudness and spectrum are also useful, hence the hybrid for the heard task.
- **Spatial map**: an egocentric grid built only from the agent's own motion (visited cells, blocked moves, sound level heard at each cell), read by a small CNN.
- **Entropy**: the PPO entropy bonus keeps the policy random; under sampled evaluation a sharper policy wastes fewer steps. It helps on MP3D, not on Replica; it is chosen on validation only.

## 3. Key findings

1. **Evaluation decides the ranking.** Greedy actions loop until the step limit; sampled actions add random detours. Several early "gains" (WavJEPA, higher entropy) were decoding effects that vanished when temperature was chosen fairly on validation.
2. **The proposed modern components do not help.** Vision (DINOv2, CLIP), memory (GRU, GTrXL), imitation (BC, DAgger) and frozen audio encoders (WavJEPA, GRAM-T) tie with or fall below the baseline (table in Section 4). The goal is invisible, so vision mainly avoids obstacles.
3. **Hearing was sound-specific.** The trained CNN encodes direction and distance for training sounds but not for new ones (distance R² 0.8 → below 0 in linear probes). Source-invariant binaural cues fix this and remove the heard/unheard gap.
4. **Memory of where the agent has been was the next bottleneck.** The spatial map cuts Replica unheard failures from 13.7% to 4.0% and lifts SPL on long and wall-bending routes from 55 to 73.
5. **Knowing the direction is not enough.** An agent given the exact goal vector (no audio) scores only 51.5 on Replica and fails on routes that bend around walls.
6. **What remains is navigation on long bent routes.** On MP3D almost all failures are 500-step timeouts; on routes longer than 20 m success is 93–97% when the route is nearly straight but 24–32% when it bends strongly. Position traces show the agent circling near the start although its map records where it has been. The released AV-WaN heard model, evaluated in our pipeline, scores 72.6 SPL / 92.4% SR on MP3D heard (published 72.3 / 93.6), so the comparison is like for like. Split by route, we match or beat it on short routes (85.0 vs. 84.0 SPL) and long straight routes (79.7 vs. 78.2), and are equally efficient when both succeed (83.8 vs. 84.8). The whole gap sits on long routes that bend: −11.9 SPL on moderately bent and −33.8 on strongly bent routes (success 29% vs. 79%). AV-WaN, ORAN and TDGP choose waypoints on a map and let a planner walk there. We tested the same split for our agent (`study/waypoints.py`, 9 × 9 waypoints on its own map, warm-started from our policy): with privileged waypoint choice the planner reaches 80.9 SPL on validation, but learned waypoints reach only 36.6 on the heard test (success 89%, paths about twice the shortest). A hybrid that may also take single steps stops using waypoints once rewards are discounted per step; its small heard gain is matched by the same extra training without waypoints. Choosing good waypoints, not walking to them, is what remains open.

## 4. What did not help

| Change | Effect on test SPL (heard / unheard) | Dataset |
| --- | --- | --- |
| Frozen DINOv2 patch features (vision) | −6.6 / −7.8 | Replica |
| GTrXL Transformer memory | −11.8\* / −15.8\* | Replica |
| 2-layer GRU on spectrogram audio | −3.6 / −2.4 | Replica |
| Frozen WavJEPA audio tokens | −6.1\* / +1.9 | Replica |
| Frozen GRAM-T audio | −0.6 / −0.1 | Replica |
| Behaviour-cloning pretraining (temperature 1) | −5.1\* unheard | Replica |
| Learned audio encoder (contrastive, task data) instead of binaural cues | +6.0 / −0.7 | Replica |
| Longer training (15M steps Replica, 20M MP3D) | Replica: validation peaks at 3–6M, then declines; MP3D: −1.0 / −3.4 vs. 5M | both |
| Depth-projected wall channels in the map | +0.7 / +0.8 (Replica); +0.2 heard (MP3D) | both |
| Larger map (63 × 63 instead of 31 × 31 cells) | −0.2 heard; +0.0 unheard | MP3D |
| Sampling scenes in proportion to their episode count | −8.4\* unheard (validation) | MP3D |
| Learned waypoints + planner on the agent's map (1M decisions, warm start) | −27.7\* heard (success +9 points, paths ~2× longer) | MP3D |

Replica rows use the validation-selected temperature unless noted, MP3D rows temperature 1; differences are paired by seed against the configuration they modify.

## 5. Protocol and caveats

- **Splits.** MP3D uses the official splits (one training scene excluded because its official impulse-response archive is corrupt). Replica uses the official test geometry and the official unheard sounds; the release lacks Replica `test_multiple_unheard`, so the sound assignment is our own seeded one ([manifest](splits/v1.0.0/manifest.json)).
- **Selection.** Configuration, entropy, temperature and checkpoint are chosen on validation only; test is used once per configuration.
- **Budget.** 5M training steps with 5 environments, less than upstream (30M / 60M), which is why our AV-Nav baseline is lower than published on MP3D heard (44.7 vs. 54.3).
- **Statistics.** 3 seeds (5 for the main Replica configurations); paired t-intervals over seeds. Published numbers come from different code and training budgets and are not directly paired.
- **Map pose.** The spatial map uses the agent's pose, as AV-WaN's maps do.

## Reproduce

Cluster setup: [study/README.md](study/README.md#cluster-setup). Each run trains from a read-only code snapshot and records its recipe, environment and asset hashes.

```bash
# train (two runs share one A100); variant names are in study/configuration.py
study/lanes.sh <worktree> <runs-dir> 5000000 "aud_binaural:101 aud_binaural:202" \
  --val-sample --keep-val-weights --eval-sharding episode
# evaluate a checkpoint on a split at a sampling temperature
EVAL_EXTRA="--temperature 0.5" study/eval_split.sh <code-snapshot> \
  splits/LATEST/test_paired_unheard.json.gz testU-T0.5 <out-dir> <run-dir>:best.pth
```

Analysis tools: `study/probe_audio.py` (linear probes), `study/repr_pretrain.py` / `study/repr_train.py` (offline encoder pretraining and fine-tuning), `study/probe_identity.py` (sound-identity probes), `study/summarize_eval.py` (paired test summary with failure breakdown), `study/make_val_heard.py` (heard-sound validation split), `study/check_binaural.py` and `study/check_gain_aug.py` (feature checks). The original greedy 18-run matrix is [v1.0.0](study/results/v1.0.0/results.json) (commit `ff29314`).

Built on [SoundSpaces v0.1.2](https://github.com/facebookresearch/sound-spaces/blob/66563626acc141a636699394c2b1731ffa685704/README.md) and Habitat 0.1.7. [License](LICENSE)
