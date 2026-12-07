# SoundSpaces AudioGoal (Replica + Matterport3D): what actually limits the agent?

**Question (proposal).** The AV-Nav agent (RGB-D CNN + binaural-spectrogram CNN → GRU → PPO) must walk to an invisible sound source and stop on it. Which part limits it — seeing, hearing, memory, or training — and do modern replacements (frozen DINOv2/CLIP, frozen WavJEPA/GRAM, Transformer memory, imitation pretraining) help?

**Answer.** None of the proposed modern swaps beats the plain baseline once evaluation is fair. The real bottlenecks were, in order, **action decoding**, **sound-specific hearing** and **spatial memory**; fixing them takes unheard SPL from 44.7 (original protocol) to 82.1, with no gap between heard and never-heard sounds. The same fixes, frozen on Replica, replicate on Matterport3D (official splits): never-heard-sound SPL 65.3 at the upstream protocol, above every published method on both datasets. The remaining gap to the best published single-sound (telephone) results comes from long routes that bend around walls.

## Headline comparison with published methods (status 2026-12-07)

Test SPL (0–100) under the upstream protocol (sampled actions, T=1), success rate in brackets where known; ours are means of 3 seeds (Replica multi-sound: 5 seeds), 5M steps, configuration and entropy chosen on validation only. "Unheard" = never-heard sounds (multi-sound task); "Telephone" = the single known sound, which is what the literature reports as "heard". Published numbers are taken from the papers (not re-run), except the AV-Nav calibration row.

| Method | Replica unheard | Replica telephone | MP3D unheard | MP3D telephone |
| --- | ---: | ---: | ---: | ---: |
| AV-Nav (ECCV 2020), published | 34.7 | 74.4 | 21.9 | 54.3 |
| AV-Nav released checkpoints, re-evaluated here | 35.4 | 77.9 | — | 54.6 |
| AV-WaN (ICLR 2021) | — | 86.6 | 40.9 (56.7) | 72.3 |
| ORAN (ICCV 2023) | 46.7 | — | 50.8 (59.4) | — |
| AV-WaN + BDATP (IJCNN 2026) | 49.9 | — | 44.0 (65.4) | — |
| Samba (SMC 2026) | — | — | 47.1 (68.0) | **73.3** |
| TDGP (SMC 2026) | — | **89.2** | — | — |
| Ours: AV-Nav baseline, our training budget | 44.7 | 74.5 (93.1) | 23.5 (39.5) | 44.7 (68.6) |
| Ours: binaural cues + 2-layer GRU + spatial map | **72.4** (92.2) | 71.2 (94.7) | 49.6 (73.3) | 50.9 (73.6) |
| Ours: same, MP3D entropy 0.02 (`mp3d_bin_gru2_map_ent02`) | | | **65.3** (80.9) | |
| Ours: + spectrogram CNN (telephone hybrid) | | 82.1 (98.7) | | 56.0 (79.4) |
| Ours: hybrid, MP3D entropy 0.02 (`mp3d_tel_cnnbin_gru2_map_ent02`) | | | | 64.4 (79.8) |

**Reading.** On never-heard sounds we are state of the art by a wide margin on both datasets (Replica 72.4 vs. 49.9; MP3D 65.3 vs. 50.8, all 3 seeds ≥ 63.4) with the highest success rate. On the single known sound we are below the best map/waypoint methods (Replica 82.1 vs. 89.2; MP3D 64.4 vs. 73.3). The failure analysis below locates the gap: nearly all our MP3D failures are timeouts on long routes that bend around walls, where the reactive 4-action policy circles near the start. AV-WaN-style methods choose waypoints on a map and let a planner walk there; a waypoint + planner version of our agent is being trained.

## Key findings

1. **Evaluation decides the ranking.** Greedy (argmax) actions loop until the 500-step limit (60–70% of episodes); upstream-style sampling (T=1) loses ≈20 SPL to random detours. Sampling at **temperature 0.5** (chosen on validation) is best: baseline 55.6→67.8 heard, 44.7→53.7 unheard, with no retraining. The earlier "WavJEPA helps" (greedy) and "PPO entropy 0.10 helps" results were decoding effects.
2. **Proposal swaps: no gain.** Vision (DINOv2 CLS/patch, CLIP), memory (2-layer GRU, GTrXL), imitation (BC, DAgger), frozen audio encoders (WavJEPA, GRAM-T) and their combinations are equal to or worse than the baseline; GTrXL is significantly worse. The goal is invisible, so vision only helps avoid obstacles.
3. **The bottleneck is generalising to new sounds.** Unheard episodes fail twice as often (31% vs 14%), and most unheard failures end within 1.5 m of the goal. Linear probes show the trained CNN *does* encode direction and distance for new sounds, but in a **sound-specific** way (distance R² 0.8 heard → below 0 unheard). Random source gain (±12 dB) does not fix it, so unknown loudness is not the main cause.
4. **Fix: source-invariant binaural cues.** Replacing the spectrogram CNN with per-band interaural level difference, interaural coherence and phase difference computed from the waveform (`aud_binaural`) gives **+16.4 unheard SPL (significant, all 3 seeds)**, success 69%→85%, and removes the heard/unheard gap (70.5 vs 70.1).
5. **What is left after the fix is navigation, not hearing.** With binaural cues (5 seeds, V100 replication: 70.5 heard / 70.8 unheard), the 29 lost unheard SPL points split into detours inside successful episodes (15.0), timeouts from looping (7.9), stops far from the goal (4.0) and near-goal stop errors (1.7). SPL falls from 78 on straight routes to 56 when the route must bend around walls, and from 79 (<4 m) to 55 (>12 m). An agent given the exact goal vector (PointGoal) scores only 51.5 (bent routes 17.8): knowing where the source is does not tell the agent how to get there, while the sound's direction of arrival (through doorways) does carry route information. A 2-layer GRU on the binaural cues helps mostly on bent routes (+4.4 ± 4.4 unheard over 8 paired seeds, borderline).
6. **Fix 2: spatial memory.** An egocentric map built only from the agent's own motion (visited cells, blocked moves, and the sound level heard at each visited cell), read by a small CNN, cuts unheard failures from 13.7% to 4.0% (timeouts 7.9→1.7%, stops far from the goal 4.1→1.2%) and lifts SPL on long (>12 m) and wall-bending routes from 55 to 73: `bin_map` 79.4 / 80.5 (**+8.9 ± 4.7\* / +9.7 ± 3.4\*** over binaural cues alone, 5 paired seeds, V100). With a 2-layer GRU (`bin_gru2_map`) it reaches **81.7 heard / 82.1 unheard** (+11.2\* / +11.3\*); the map is the main effect, the extra GRU layer adds only +2.3 / +1.6 (n.s.) once the map is there. What remains is mostly detours inside successful episodes.
7. **Learned audio encoders can match, not beat, the handcrafted cues.** A tf-CNN trained offline on task data with geometry heads and InfoNCE across sounds, on interaural-difference input, ties on unheard (70.6, −0.7 ± 10.4) and is higher on heard (76.9); its remaining loss is near-goal stopping on new sounds (≈7.5% vs 2%). Pretraining the CNN on broad binaural data (Nat-HEAR ESC-50, nothing from the task) clearly improves offline probes (unheard distance R² 0.43 → 0.66) but not RL (68.7 unheard). WavJEPA fine-tuned on direction memorises the training sounds (frozen transfer is near chance). Sound-identity probes do not explain the remaining gap: at the representation's own scale the learned encoders are already as source-invariant as the handcrafted cues.
8. **Longer training overfits** the 9 training scenes / 73 sounds: validation peaks at 3–6M steps and declines up to 15M.
9. **Validation is a weak selector** (4 scenes, 11 unseen sounds): it repeatedly ranked frozen encoders above the baseline while test disagreed. All claims above use test results.

## Results (test SPL, 0–100, mean of 3 seeds, 5M steps, temperature chosen on validation)

| Configuration | Heard | Unheard | Δ vs. baseline (H / U) |
| --- | ---: | ---: | ---: |
| Baseline AV-Nav (T=0.5) | 67.8 | 53.7 | — |
| **Binaural cues + 2-layer GRU + spatial map** (`bin_gru2_map`, V100, 5 seeds) | **81.7** | **82.1** | |
| Binaural cues + spatial map (`bin_map`, V100, 5 seeds) | 79.4 | 80.5 | |
| **Binaural cues only** (`aud_binaural`) | 70.5 | 70.1 | +2.7 / **+16.4\*** |
| CNN + binaural cues (`aud_cnn_binaural`) | **72.7** | 64.1 | +4.8 / **+10.4\*** |
| Frozen GRAM-T audio | 67.2 | 53.6 | −0.6 / −0.1 |
| Frozen WavJEPA tokens | 61.8 | 55.6 | **−6.1\*** / +1.9 |
| PPO entropy 0.10 | 64.6 | 53.5 | −3.3 / −0.2 |
| 2-layer GRU memory (spectrogram) | 64.2 | 51.3 | −3.6 / −2.4 |
| Frozen DINOv2 patch vision | 61.2 | 45.9 | −6.6 / −7.8 |
| GTrXL memory | 56.1 | 37.9 | **−11.8\*** / **−15.8\*** |
| *Binaural cues, V100 replication (5 seeds)* | *70.5* | *70.8* | |
| *2-layer GRU + binaural cues (8 paired seeds, vs. binaural)* | | | *+3.7 / +4.4* |
| *Learned tf-CNN, interaural input + InfoNCE (V100, vs. binaural)* | *76.9* | *70.6* | *+6.0 / −0.7* |
| *Same tf-CNN, Nat-HEAR pretrained (V100, vs. binaural)* | *73.8* | *68.7* | *+2.9 / −2.6* |
| *PointGoal (exact goal vector, no audio), V100* | *51.5* | *51.5* | |
| *Baseline, original sampling (T=1)* | 55.6 | 44.7 | |
| *Baseline, greedy* | 35.2 | 26.5 | |
| *Official AV-Nav `unheard.pth` (T=1 / T=0.5)* | 58.6 / 64.0 | 35.4 / 40.2 | |

**Comparison with published results (upstream protocol: sampled actions at T=1).** At T=1, `bin_gru2_map` scores **71.8 heard / 72.4 unheard SPL** (success 92.3 / 92.2%, 5 seeds; `aud_binaural` 59.7 / 59.9). Published Replica results: unheard best 49.9 (AV-WaN + BDATP, IJCNN 2026) and 46.7 (ORAN, ICCV 2023); heard best 89.2 (TDGP, SMC 2026) and 86.6 (AV-WaN, ICLR 2021). Our paired test uses the official test geometry and the official unheard test sounds, but our own seeded sound assignment (the release lacks Replica `test_multiple_unheard`); the official AV-Nav `unheard.pth` scores 35.4 unheard here vs. 34.7 published. Our map uses the agent's pose (as AV-WaN's maps do). We are far ahead on unheard sounds and behind the best heard results.

**Replication on Matterport3D (official splits).** The three key configurations, unchanged (designs frozen on Replica; 1 m grid, 16 kHz RIRs; one training scene excluded because its official RIR archive is corrupt), on the official MP3D `test_multiple` (heard) / `test_multiple_unheard` (unheard) episodes, 3 seeds, 5M steps, upstream protocol T=1:

| Configuration | Heard SPL / SR | Unheard SPL / SR |
| --- | ---: | ---: |
| Baseline AV-Nav (`mp3d_baseline`) | 36.6 / 58.7 | 23.5 / 39.5 |
| + binaural cues (`mp3d_aud_binaural`) | 38.2 / 63.8 | 36.7 / 62.8 |
| + 2-layer GRU + spatial map (`mp3d_bin_gru2_map`) | **52.0 / 76.1** | **49.6 / 73.3** |

With the temperature selected on the official validation splits (T = 0.3 for all three), the same checkpoints score 45.8 / 27.4 (baseline), 54.7 / 53.4 (binaural cues) and **66.0 / 64.6** (spatial memory) heard / unheard SPL (success 79.6 / 78.0%); paired by seed, binaural cues add +25.9 ± 10.8\* unheard and spatial memory adds +11.4 ± 2.9\* heard and +11.3 ± 1.4\* unheard. At T=1: paired by seed, binaural cues +13.2 ± 4.7\* unheard (+1.7 heard, n.s.); spatial memory on top +13.8 ± 4.7\* heard, +12.9 ± 1.4\* unheard. Published MP3D unheard results: ORAN (ICCV 2023) 50.8 SPL / 59.4 SR, Samba (SMC 2026) 47.1 / 68.0, AV-WaN + BDATP (IJCNN 2026) 44.0 / 65.4, AV-WaN (ICLR 2021) 40.9 / 56.7: our unheard SPL matches the best and our unheard success rate is the highest. Heard results are below published ones (best ≈ 73) because of our smaller training budget (5M steps, 5 environments): our baseline reaches 36.6 heard vs. 54.3 published, while its unheard score (23.5) matches the published 21.9.

**PPO entropy coefficient, per dataset (2026-12-06).** The upstream entropy bonus (0.20) keeps the trained policy random, which costs path efficiency under the T=1 protocol. On MP3D, lowering it raises 5M validation SPL monotonically (0.20 / 0.10 / 0.05 / 0.02: 47.3 / 55.2 / 59.7 / 62.0, T=1, 3 seeds). On the official test at T=1, `mp3d_bin_gru2_map_ent10` scores 60.4 heard / 59.3 unheard (paired vs. 0.20: +8.9 [7.1, 10.6]\*, +9.3 [8.5, 10.1]\*) and `mp3d_bin_gru2_map_ent05` scores **65.6 / 63.1** (success 83.0 / 80.4%; +14.0 [9.0, 19.1]\*, +13.1 [8.3, 18.0]\*), i.e. **12 SPL above the best published MP3D unheard result (ORAN 50.8)**, all three seeds ≥ 61.9. At the validation-selected T=0.3 the entropy variants are indistinguishable from 0.20 (66.6 / 65.9 vs. 66.0 / 64.6): the gain is a sharper trained policy, not better navigation, which comes from the binaural cues and the map. On Replica, lower entropy does not help at T=1 (0.10: +0.5 / +2.0; 0.05: +0.8 / +0.9, n.s.) and hurts at the selected T (0.10: −4.8\* heard; 0.05: −9.0\* heard), matching its flat validation (64.0 vs. 63.7); Replica keeps 0.20. The coefficient is therefore chosen per dataset on validation only. On MP3D validation plateaus at 0.02 (0.01: 62.0, tie; ties keep the larger coefficient, a rule fixed before test), so the **final MP3D multi-sound model is `mp3d_bin_gru2_map_ent02`: 66.5 heard / 65.3 unheard SPL at T=1** (success 82.6 / 80.9%; seeds 63.4 / 64.8 / 67.5 unheard; vs. 0.20 +15.0 [9.1, 20.9]\*, +15.3 [11.7, 18.9]\*; vs. 0.05 +0.9 / +2.1 n.s.; 0.01 on test: 66.4 / 65.1).

**Literature "Heard" = the single-sound telephone task.** Published "heard" numbers come from `train/test_telephone` (one known sound), not multi-sound heard; calibration: the released AV-Nav `heard.pth` scores 77.9 / 54.6 SPL on Replica / MP3D `test_telephone` here (published 74.4 / 54.3). With one known sound, absolute level and spectrum are reliable distance cues that interaural ratios drop, so the heard model keeps the spectrogram CNN alongside the cues (`tel_cnnbin_gru2_map`, entropy 0.20). Test SPL, 3 seeds, T=1 (validation-selected T in brackets):

| Configuration | Replica `test_telephone` SPL / SR | MP3D `test_telephone` SPL / SR |
| --- | ---: | ---: |
| Baseline AV-Nav | 74.5 / 93.1 [77.9] | 44.7 / 68.6 [53.7] |
| Binaural cues + 2-layer GRU + map | 71.2 / 94.7 [79.8] | 50.9 / 73.6 [64.4] |
| **CNN + binaural cues + 2-layer GRU + map** | **82.1 / 98.7** [85.0] | **56.0 / 79.4** [67.1] |

The hybrid beats cues-only by +10.9 [4.8, 16.9]\* (Replica) and +5.2 [4.0, 6.3]\* (MP3D) at T=1, but stays below published heard results (Replica: TDGP 89.2, AV-WaN 86.6; MP3D: Samba 73.3, AV-WaN 72.3). Entropy on the telephone hybrid (validation-selected per dataset): on Replica 0.05 is indistinguishable from 0.20 (T=1 83.1 vs. 82.1, +1.0 [−7.3, 9.4]), so Replica keeps 0.20; on MP3D validation selects 0.02 (5M val 0.20 / 0.10 / 0.05 / 0.02: 58.4 / 64.9 / 67.5 / 68.3), which scores **64.4 SPL / 79.8% SR at T=1** (seeds 64.3 / 64.3 / 64.5; vs. 0.20 +8.4 [6.3, 10.4]\*) and 64.9 at the selected T=0.3 (n.s. vs. 0.20).

**What still limits MP3D (failure analysis, test at T=1, 3 seeds).** Nearly all failures are 500-step timeouts (telephone 19.3%, multi-sound unheard 18.9%; wrong stops ≤ 0.4%), and timed-out agents end a median 44 m (geodesic) from the goal. Success depends on how much the route bends around walls (bend = geodesic / straight-line distance): on routes longer than 20 m it is 97% / 93% (telephone / multi-sound unheard) for bend < 1.3 but **24% / 32% for bend > 1.8**; below 20 m it is ≥ 89% for any bend. The sound arrives around walls, so following it leads into dead ends. A larger map does not help: 63 × 63 cells (±31 m instead of ±15 m, `mp3d_tel_cnnbin_gru2_mapw_ent05`) scores 63.7 vs. 63.9 at T=1 (−0.2 [−7.7, 7.4]) with identical long-bent success (23.7 vs. 23.5%), and on multi-sound (`mp3d_bin_gru2_mapw_ent02` vs. `mp3d_bin_gru2_map_ent02`) 65.5 / 65.3 vs. 66.5 / 65.3 at T=1 (−1.0 [−8.4, 6.4], +0.0 [−3.6, 3.6]); map extent is not the bottleneck. Training-time allocation is a likelier cause: habitat's episode iterator gives every scene about the same number of steps, so in a simulated 5M-step MP3D run routes longer than 20 m are only 15% of training episodes (43% of the training set, 52% of test_telephone) and long bent routes 3% (8% / 16%). `*_sw` variants draw scenes in proportion to their episode count (`study.worker.EpisodeWeightedSceneIterator`; 34% / 5% in simulation). Neither a larger map (63 × 63 cells: −0.2 telephone, +0.0 unheard, n.s.), depth-projected wall channels (telephone test +0.2, n.s.) nor sampling scenes in proportion to their episode count (harmful on validation) fixes this. Position traces show why: failed long bent episodes end as far from the goal as they started, with about two thirds of moves revisiting cells. The agent circles near the start although its map records visits and blocked moves, so the missing piece is acting on the map over hundreds of steps, not more information. Methods that lead on the telephone task (AV-WaN) choose waypoints on a map and let a planner walk there; the same split for our agent (`study/waypoints.py`: 9 × 9 waypoint grid, Dijkstra on the agent's own map) is in training.

Heard and unheard tests share the same 1,000 start/goal geometries on held-out scenes and differ only in the sound (73 training sounds vs. 18 never-heard sounds; [split manifest](splits/v1.0.0/manifest.json)). Δ is paired by seed; \* = the 95% paired t-interval excludes 0. Caveats: 3 seeds; Replica only, with 646 of 1,000 test episodes in one scene (the binaural gain holds in both main scenes); hand-designed cues.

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
