# SoundSpaces AudioGoal: what actually limits the agent?

An agent must walk to an invisible sound source in a 3D house and stop on it (SoundSpaces AudioGoal, Replica and Matterport3D). We asked which part of the standard AV-Nav agent (RGB-D CNN + binaural-spectrogram CNN → GRU → PPO) limits it, and whether modern components (frozen DINOv2/CLIP, WavJEPA/GRAM audio, Transformer memory, imitation pretraining) help.

**Summary.** None of the proposed modern swaps beats the plain baseline once evaluation is fair. The real bottlenecks were **hearing that generalises to new sounds**, **spatial memory**, and finally **long routes that bend around walls**. Binaural cues and a map fix the first two (never-heard sounds: Replica 72.4, Matterport3D 65.3 SPL). For the third we turned the agent into a **localise-then-plan** agent: the policy also predicts where the sound is, these guesses are accumulated into a map of likely source positions, and a shortest-path planner on the agent's own depth map walks there; the learned policy keeps control near the source and decides when to stop. This gives Replica 90.2 and Matterport3D 78.1 SPL on never-heard sounds (best published 63.3 and 52.2). On the standard heard task (the telephone), the same agent built on a telephone-trained policy reaches 77.2 on Matterport3D, above the best published 73.7, and 88.6 on Replica (success 99.9%), second to the best published 89.2: the remaining gap is path length, not success.

Final report (CVPR format, with the Agent Log): [final_report_v2/](final_report_v2/main.tex) (the submitted version; `final_report/` is an earlier draft kept for the history). Branches: `main` holds all code and the report; `replica-audiogoal` is the same history under the name we developed it on. Step-by-step method explainer with real episode traces: [presentation/explainer/](presentation/explainer/README.md).

## 1. Comparison with published methods

Test SPL (0–100), success rate (SR, %) in brackets. "Heard" is the standard single-sound telephone task; "unheard" uses sounds never heard in training. Published numbers are copied from each paper's main table (depth setting), not re-run. Ours: upstream evaluation protocol (sampled actions, temperature 1), mean of 3 seeds (Replica unheard: 5), one model per column as in the papers.

| Method | Replica heard | Replica unheard | MP3D heard | MP3D unheard |
| --- | ---: | ---: | ---: | ---: |
| AV-Nav (Chen et al., ECCV 2020) | 74.4 (91.4) | 34.7 (50.9) | 54.3 (67.7) | 21.9 (33.5) |
| AV-WaN (Chen et al., ICLR 2021) | 86.6 (98.7) | 34.7 (52.8) | 72.3 (93.6) | 40.9 (56.7) |
| ORAN (Chen et al., ICCV 2023) | 84.2 (96.7) | 46.7 (60.9) | 73.7 (93.5) | 50.8 (59.4) |
| AGVP ([arXiv 2510.11760](https://arxiv.org/abs/2510.11760)) | 80.2 (94.6) | 46.8 (66.5) | 63.3 (90.2) | 41.2 (60.8) |
| ASGF-Nav ([arXiv 2604.02389](https://arxiv.org/abs/2604.02389)) | 82.7 (94.5) | 63.3 (76.5) | 59.1 (87.6) | 52.2 (66.4) |
| AV-WaN + BDATP ([arXiv 2604.05007](https://arxiv.org/abs/2604.05007)) | 79.2 (96.5) | 49.9 (70.7) | 66.4 (85.4) | 44.0 (65.4) |
| Samba ([arXiv 2607.13110](https://arxiv.org/abs/2607.13110)) | 78.3 (93.4) | 42.4 (72.8) | 73.3 (95.0) | 47.1 (68.0) |
| TDGP ([arXiv 2609.17421](https://arxiv.org/abs/2609.17421)) | **89.2** (98.7) | 41.7 (60.0) | 62.6 (73.7) | 36.1 (42.2) |
| AV-Nav, trained by us (5M steps) | 74.5 (93.1) | 42.6 (64.8) | 44.7 (68.6) | 23.2 (38.9) |
| Ours, policy only (Dec 7) | 82.1 (98.7) | 72.4 (92.2) | 64.4 (79.8) | 65.3 (80.9) |
| **Ours, localise-then-plan** | 88.6 (99.9) | **90.2** (97.4) | **77.2** (99.2) | **78.1** (97.8) |

"Ours, policy only" = binaural cues + 2-layer GRU + spatial map; the heard (telephone) model also keeps the spectrogram CNN and is trained on the telephone sound; PPO entropy chosen on validation per dataset (Replica 0.20, MP3D 0.02). "Ours, localise-then-plan" = the same policy with a goal head, run inside the localise-then-plan controller of Section 2b; as in the papers, the heard column uses models trained on the telephone and the unheard column models trained on the 73 multi-sound training sounds. The multi-sound models, which never heard the telephone, score 79.7 (Replica) and 77.4 (MP3D) on the telephone test. The heard column of every row is the single-sound telephone task. Sanity check of our evaluation: the released AV-Nav checkpoints score 77.9 / 35.4 (Replica heard / unheard) and 54.6 (MP3D heard) here, close to the published 74.4 / 34.7 / 54.3.

## 2. What made the difference

Each row adds one change to the row above (test SPL, same protocol as Section 1; \* = 95% paired t-interval over seeds excludes 0). All numbers are generated from the per-episode result files by `study/final_table.py`. [study/ABLATION.md](study/ABLATION.md) maps every row to the code, variant name, commands and runs behind it. The Replica unheard baseline was trained on A100 GPUs with the same recipe; the other Replica unheard rows on V100 (binaural cues on A100 give +19.5\* over the same-GPU baseline).

**Never-heard sounds**

| Configuration | Replica | MP3D |
| --- | ---: | ---: |
| AV-Nav baseline (trained by us) | 42.6 | 23.2 |
| + binaural cues instead of the spectrogram CNN | 59.9 (+17.3\*) | 36.6 (+13.4\*) |
| + spatial map + 2-layer GRU | 72.4 (+12.4\*) | 50.0 (+13.4\*) |
| + entropy chosen on validation (MP3D 0.02; Replica keeps 0.20) | 72.4 | 65.3 (+15.3\*) |
| + goal head (auxiliary loss; policy acts alone) | 78.1 (+6.4) | 65.2 (−0.1) |
| + localise & plan (Section 2b) | 89.9 (+11.9\*) | **78.1** (+12.9\*) |
| + wall edges in the planner's map (Replica only, finding 10) | **90.2** (+0.3) | — |

The last two rows have 3 seeds (101/202/303); their Δ is paired over these seeds, so on Replica it is not the difference of the shown means (the rows above have 5 seeds). The goal head alone is within seed noise on both datasets; its value is that its predictions feed the localiser.

**Heard (telephone)**

| Configuration | Replica | MP3D |
| --- | ---: | ---: |
| AV-Nav baseline (trained by us) | 74.5 | 44.7 |
| binaural cues + spatial map + 2-layer GRU | 71.2 | 50.9 (+6.2\*) |
| + spectrogram CNN kept alongside the cues | 82.1 (+10.9\*) | 56.0 (+5.2\*) |
| + entropy chosen on validation (MP3D 0.02; Replica keeps 0.20) | 82.1 | 64.4 (+8.4\*) |
| + goal head (auxiliary loss; policy acts alone) | 75.4 (−6.6\*) | 64.4 (+0.1) |
| + localise & plan (Section 2b) | 87.3 (+11.8\*) | **77.2** (+12.8\*) |
| + wall edges in the planner's map (Replica only, finding 10) | 88.4 (+1.1\*) | — |
| + level evidence in the belief (Replica only, finding 12) | **88.6** (+0.1) | — |

On Replica the goal head costs the telephone policy 6.6 SPL when it acts alone, but the localise-then-plan agent built on it gains 11.8 on top (success 99.9%; 2 failures in 3,000 episodes against 324 for the multi-sound model). The telephone-trained heads fixed the multi-sound models' main heard failure: their distance estimates for the unfamiliar telephone were about half the true distance, so they stopped early (Replica 79.7, success 89.2%). On validation the telephone-trained configuration beat the multi-sound one by +11.0 [+9.5, +12.4] SPL on Replica and +1.7 [+0.6, +2.9] on MP3D (episode-paired bootstrap); on test the gains were +7.6 [+6.4, +8.8] and −0.2 [−0.9, +0.5].

- **Binaural cues**: per-band interaural level difference, coherence and phase difference computed from the waveform. They do not depend on what the sound is, so they transfer to new sounds; with one known sound, loudness and spectrum are also useful, hence the hybrid for the heard task.
- **Spatial map**: an egocentric grid built only from the agent's own motion (visited cells, blocked moves, sound level heard at each cell), read by a small CNN.
- **Entropy**: the PPO entropy bonus keeps the policy random; under sampled evaluation a sharper policy wastes fewer steps. It helps on MP3D, not on Replica; it is chosen on validation only.

## 2b. Localise-then-plan

The end-to-end policy hears the direction well but wanders on long routes that bend around walls (Section 3, finding 6). The localise-then-plan agent keeps the learned policy for hearing, the final approach and STOP, and hands long-range walking to a planner (`study/localise.py`, `study/evaluate.py --planner belief`).

1. **Goal head.** During PPO training a linear layer on the policy's recurrent state predicts the source's log-distance and bearing, (log(1 + d), cos b, sin b), with an MSE auxiliary loss (weight 1). The label comes from the simulator's point-goal sensor during training only; at test time the agent gets no goal information.
2. **Belief over source positions.** A grid of world cells (the simulator's navigation grid: Replica 0.5 m, MP3D 1 m) within 60 m of the start holds a log-posterior. Each time the agent reaches a new (cell, heading) pose, every cell gets the log-likelihood of the head's bearing and distance prediction (von Mises in bearing, Gaussian in log-distance; MP3D: κ = 3, σ = 0.5, fixed before evaluation). Older evidence fades (log-posterior × 0.85 per update). Bearings taken from different places triangulate the source; the estimate is the most likely cell.
3. **Planner.** Shortest path on the agent's own map of the house, built from what it has seen in depth (a cell is blocked when an obstacle point lies within 0.3 cell widths of the cell centre), towards the estimate; the planner outputs forward / turn-left / turn-right and never stops.
4. **Handover.** The planner acts only while the agent is farther than a handover radius from the estimate (MP3D 3 m, and only after the first 20 steps; Replica 0.5 m). Otherwise the policy acts. On Replica, STOP is also blocked while the goal head predicts a distance above 0.5 m.

Replica uses a heavier-tailed likelihood (a von Mises + uniform mixture per predicted-distance bin, fitted on validation) and adds the goal heads of the other two seeds as extra evidence (3× head inference); this was the 10th Replica setting compared on validation and the first to pass the pre-registered rule (pooled heard + unheard validation, episode-paired 95% CI above 0: +1.4 [+0.7, +2.3] SPL over the first Replica configuration). The MP3D settings (handover, decay, obstacle radius, engage-after) were chosen among about 20 settings on validation. Both configurations were fixed before any test run and each was tested once per seed. For the heard (telephone) column the same configurations run on telephone-trained policies with a goal head (`tel_cnnbin_gru2_map_aux1`, `mp3d_tel_cnnbin_gru2_map_ent02_aux1`); on Replica the extra goal heads are those of the other two telephone seeds. The controller arm (Replica: none / handover 1 m / the configuration above; MP3D: none / the configuration above) was chosen by mean validation SPL on `val_telephone`.

The agent uses its own position and heading (from the simulator, as the AV-WaN maps do) for the map, the belief grid and the planner; it does not use the navigation mesh or the source position. A leak check confirmed that actions are identical whether or not the point-goal sensor is present in the observation.

## 3. Key findings

1. **Evaluation decides the ranking.** Greedy actions loop until the step limit; sampled actions add random detours. Several early "gains" (WavJEPA, higher entropy) were decoding effects that vanished when temperature was chosen fairly on validation.
2. **The proposed modern components do not help.** Vision (DINOv2, CLIP), memory (GRU, GTrXL), imitation (BC, DAgger) and frozen audio encoders (WavJEPA, GRAM-T) tie with or fall below the baseline (table in Section 4). The goal is invisible, so vision mainly avoids obstacles.
3. **Hearing was sound-specific.** The trained CNN encodes direction and distance for training sounds but not for new ones (distance R² 0.8 → below 0 in linear probes). Source-invariant binaural cues fix this and remove the heard/unheard gap.
4. **Memory of where the agent has been was the next bottleneck.** The spatial map cuts Replica unheard failures from 13.7% to 4.0% and lifts SPL on long and wall-bending routes from 55 to 73.
5. **Knowing the direction is not enough.** An agent given the exact goal vector (no audio) scores only 51.5 on Replica and fails on routes that bend around walls.
6. **The remaining failures of the policy were navigation on long bent routes.** On MP3D almost all failures are 500-step timeouts; on routes longer than 20 m success is 93–97% when the route is nearly straight but 24–32% when it bends strongly. Position traces show the agent circling near the start although its map records where it has been. The released AV-WaN heard model, evaluated in our pipeline, scores 72.6 SPL / 92.4% SR on MP3D heard (published 72.3 / 93.6), so the comparison is like for like. Split by route, we match or beat it on short routes (85.0 vs. 84.0 SPL) and long straight routes (79.7 vs. 78.2), and are equally efficient when both succeed (83.8 vs. 84.8). The whole gap sits on long routes that bend: −11.9 SPL on moderately bent and −33.8 on strongly bent routes (success 29% vs. 79%). AV-WaN, ORAN and TDGP choose waypoints on a map and let a planner walk there. We tested the same split for our agent (`study/waypoints.py`, 9 × 9 waypoints on its own map, warm-started from our policy): with privileged waypoint choice the planner reaches 80.9 SPL on validation, but learned waypoints reach only 36.6 on the heard test (success 89%, paths about twice the shortest). A hybrid that may also take single steps stops using waypoints once rewards are discounted per step; its small heard gain is matched by the same extra training without waypoints. Choosing good waypoints, not walking to them, was the open problem.
7. **Localising the source and planning to it solves the long routes.** The localise-then-plan agent (Section 2b) aims the planner at its own estimate of the source instead of learning waypoints. Over the same checkpoints without the planner it adds +12.3 / +12.9 SPL on MP3D (multi-sound heard / unheard test, success 82 → 98%), and +11.9 SPL on Replica unheard. For one MP3D checkpoint on validation, giving the planner the true source position instead of the belief raises SPL from 75.7 / 73.5 to 82.9 / 80.7 (heard / unheard), so localisation, more than walking, limits it.
8. **Replica's remaining errors are systematic mislocalisation.** In one unseen Replica scene (apartment_2) all three seeds' goal heads point more than 60° off on 54% of steps far from the source, and their errors are strongly correlated (r = 0.86–0.89), so ensembling or robust likelihoods help only a little (+1.4 SPL on validation).

9. **On the Replica heard task the remaining gap is path length.** With telephone-trained goal heads the agent succeeds on 99.9% of telephone test episodes (TDGP: 98.7%) but its SPL is 88.6 against TDGP's 89.2 (87.3 before the wall-edge fix of finding 10, 88.4 before the level evidence of finding 12), so it reaches the source on slightly longer paths. The policy alone, by contrast, still fails mostly by 500-step timeouts in one scene (apartment_2 on validation).

10. **Walls between navigation nodes were invisible to the planner's map; marking them shortens paths.** Even when given the true source position, planning on the agent's own map scored 93.0 SPL on Replica `val_telephone` against 98.6 on the simulator's navigation graph. Position traces of the 16 worst episodes show out-and-back detours into dead ends. In SoundSpaces the agent moves along the edges of a 0.5 m grid, and walls usually stand between two nodes, i.e. on an edge. The map marked only cells (and, to keep walls from blocking the nodes beside them, only depth points within 0.15 m of a cell centre), so the planner found each wall edge by bumping into it. Marking an edge when a depth obstacle point lies near the middle of the segment joining two adjacent nodes, and charging an extra cost C for crossing such an edge the agent has not walked, raised the true-source diagnostic from 93.0 to 94.6 (C = 4, chosen among 4 / 16 / 64 on validation). In the full heard agent it added +1.24 [+0.67, +1.82] SPL on `val_telephone` and +1.14 [+0.77, +1.56] on the test (episode-paired bootstrap, 3 seeds), giving 88.4. The same C = 4, not re-tuned, was then added to the other three columns, each adopted only if its validation paired interval excluded 0: Replica unheard passed (+1.06 [+0.11, +1.98]) and gained +0.30 [−0.29, +0.93] on the test (89.9 → 90.2, not separable from noise); MP3D heard (+0.62 [−0.20, +1.45]) and unheard (+0.59 [−0.50, +1.67]) improved on validation but not clearly, and keep the planner without wall edges.
11. **One validation region has inconsistent audio.** On Replica `val_telephone` the remaining localisation loss sits in `apartment_2`, almost entirely for sources in its southern part (z < −4.5 m: 35.8 SPL vs. 88.5 with the true source position; rest of the scene 77.5 vs. 88.9). There the goal heads' bearing error is near-random even within 1 m of the source. A check of the simulator's binaural impulse responses (left/right energy of the direct sound vs. the geometric side of the source, pairs 0.4–2 m apart with an unobstructed path) agrees 99% in the northern part but 81% in the southern part; all 9 training scenes and the other 3 validation scenes agree 98–100%. We therefore stopped tuning localisation on this validation loss. Test scenes were not checked.
12. **Loudness differences between visited places localise the source independently of the goal heads.** The three goal heads share inputs and their bearing errors correlate (0.86–0.89), so summing them adds little. The broadband level at each visited place follows L = a − 20α·log10(d) within an episode (fitted on 360 training-scene episodes: α = 0.69, within-episode R² = 0.57; 0.64 in the multi-room apartment_0); profiling out the unknown source level a gives a likelihood over source cells that the belief adds (σ inflated from 3.6 to 9.7 dB for step-to-step correlation 0.75; nothing tuned on validation). Replica `val_telephone`: +0.35 [+0.09, +0.65] over the wall-edge agent (14th candidate for this column) → adopted; test once: 88.56 vs 88.42, +0.15 [−0.04, +0.35], not separable from noise. On validation the level law fails in apartment_2 (R² 0.01–0.04) but holds in the other scenes (0.44–0.70). Follow-ups were rejected on validation: a per-episode attenuation slope (−0.08 [−0.34, +0.18]) and a heavier level weight (σ 4: −0.84 [−1.67, −0.13] on a held-out half), so where the goal heads fail the level cue fails as well a training-fitted prior over the start-to-source distance (−0.21 [−0.64, +0.21]) and a training-fitted prior on the source level (−0.09 [−0.57, +0.32]) did not help either (19 candidates in total for this column, 4 tested).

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
| Learned waypoints + planner on the agent's map (1M decisions, warm start) | −27.7\* heard (paths ~2× longer) | MP3D |

Replica rows use the validation-selected temperature unless noted, MP3D rows temperature 1; differences are paired by seed against the configuration they modify.

## 5. Protocol and caveats

- **Splits.** MP3D uses the official splits (one training scene excluded because its official impulse-response archive is corrupt). Replica uses the official test geometry and the official unheard sounds; the release lacks Replica `test_multiple_unheard`, so the sound assignment is our own seeded one ([manifest](splits/v1.0.0/manifest.json)).
- **Selection.** Configuration, entropy, temperature and checkpoint are chosen on validation only; test is used once per configuration.
- **Budget.** 5M training steps with 5 environments, less than upstream (30M / 60M), which is why our AV-Nav baseline is lower than published on MP3D heard (44.7 vs. 54.3).
- **Statistics.** 3 seeds (5 for the main Replica configurations); paired t-intervals over seeds. Published numbers come from different code and training budgets and are not directly paired.
- **Map pose.** The spatial map, the belief grid and the planner use the agent's pose, as AV-WaN's maps do.
- **Hybrid agent.** The localise-then-plan agent is a learned policy plus a classical planner; its gain over the policy alone is measured on the same checkpoints (rows "goal head" and "localise & plan" in Section 2).
- **Heard protocol.** The published heard columns are the single-sound telephone task, evaluated on the official telephone test split (1,000 episodes per dataset). Our heard column uses telephone-trained models, as the papers do; the multi-sound models (never trained on the telephone) score 79.7 / 77.4 there. Their multi-sound heard results (test sounds also used in training; MP3D `test_multiple` 79.6 SPL, Replica `test_paired_heard` 88.6) are a different task and are not compared with the published heard numbers.
- **Selection count.** Replica's localise-then-plan configuration was the 10th setting compared on validation, MP3D's one of about 20; validation was used for every choice and the test once per configuration. For the heard column, three candidates were compared on `val_telephone` (multi-sound model; distance-rescaled multi-sound model, rejected; telephone-trained model with 2–3 controller arms), then tested once. A second Replica round after that test (likelihood refitted on the telephone heads; planner obstacle cost 4 or 16) passed no pre-registered rule on validation (best +0.5 [−0.04, +1.07]) and was not tested. A third round (adding the multi-sound models' goal heads to the belief) failed its rule on validation (−1.38 [−2.11, −0.63]) and was not tested. The fourth (wall edges, finding 10; the 9th candidate for this column) passed on validation and was tested once. A fifth (wall edges with a higher cost for edges seen as a whole wall face, 10th candidate) helped with the true source position on validation (+0.71 [+0.06, +1.33]) but lost −1.57 [−2.25, −0.86] in the full agent and was not tested: with an uncertain source estimate, higher wall costs commit the agent to long detours towards wrong targets. A sixth (11th candidate: turning in place to see all four headings before a path through unseen cells, which costs steps but no SPL path length) gained +0.97 [+0.39, +1.58] with the true source position but −0.20 [−0.88, +0.45] in the full agent (SNA 72.5 → 55.6) and was not tested. A seventh (12th candidate: steering to the posterior's expected-distance minimiser instead of its maximum) lost −0.31 [−0.82, +0.19] on validation and was not tested. An eighth (13th candidate: the planner acts only within 6 m of its target, the policy beyond) lost −0.71 [−1.42, +0.00] and was not tested. Later rounds: level evidence in the belief (14th candidate, finding 12) passed on validation and was tested once; the 15th–19th candidates (per-episode attenuation slope, heavier level weights, training-fitted priors over the start-to-source distance and over the source level) failed their rule on validation and were not tested; two planner changes (a cost for unseen cells, denser depth projection) were stopped before becoming candidates because they did not help even with the true source position. The remaining Replica heard loss sits in far-range localisation in multi-room apartments (test apartment_1 carries 96% of it), where binaural cues point at doorways.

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

Localise-then-plan evaluation (configurations of Section 2b; scripts in `runs/diag-loc-v1/final-*.sh` record the exact commands):

```bash
python -m study.evaluate --variant mp3d_bin_gru2_map_ent02_aux1 --checkpoint <run>/best.pth \
  --split-path <split>.json.gz --sample --seed 2027 --temperature 1.0 \
  --planner belief --belief-decay 0.85 --obstacle-radius 0.3 --handover 3 --engage-after 20
```

Analysis tools: `study/probe_audio.py` (linear probes), `study/repr_pretrain.py` / `study/repr_train.py` (offline encoder pretraining and fine-tuning), `study/probe_identity.py` (sound-identity probes), `study/summarize_eval.py` (paired test summary with failure breakdown), `study/make_val_heard.py` (heard-sound validation split), `study/check_binaural.py` and `study/check_gain_aug.py` (feature checks). The original greedy 18-run matrix is [v1.0.0](study/results/v1.0.0/results.json) (commit `ff29314`).

Built on [SoundSpaces v0.1.2](https://github.com/facebookresearch/sound-spaces/blob/66563626acc141a636699394c2b1731ffa685704/README.md) and Habitat 0.1.7. [License](LICENSE)
