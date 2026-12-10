# Telephone-trained goal-head policies for the heard (telephone) column (2026-12-09/10)

Formal training runs (6) and evaluation-only runs whose numbers replace the heard column of README
Section 1 and the Dec 10 talk. All per-seed numbers, checkpoint SHA-256s, training curves and the
planner record of each evaluation are in `results.json`.

## Why
The multi-sound localise-then-plan models (record `2026-12-09-localise-then-plan`) never heard the telephone;
on `test_telephone` Replica reached 79.7 (success 89.2%), failures = early STOPs, goal-head distance
for the telephone ~0.5 x true. Two pre-registered lines (TASK_STATE 2026-12-09 15:24):
(A) eval-only distance rescaling k (fitted k = 1.65 on Replica val_telephone): val -2.51 [-3.92, -1.09] -> rejected, no test.
(B) train telephone policies with the goal head, select the controller arm on `val_telephone`, test once.

## Training (line B)
| Run (scratch `runs/tel-5m-v2/`) | Variant | Job (node, partition) | best.pth = in-run val |
| --- | --- | --- | --- |
| `tel_cnnbin_gru2_map_aux1-{101,202,303}` | Replica telephone, binaural + spectrogram CNN + map + 2-layer GRU, goal head (aux 1.0), entropy 0.20 | 30756022 (gpu-0001, gpu8_medium), 30756023 (gpu-0005, gpu8_medium), 30756024 (gpu-0006, gpu8_long) | 3.0M / 3.0M / 4.0M |
| `mp3d_tel_cnnbin_gru2_map_ent02_aux1-{101,202,303}` | MP3D telephone, same + entropy 0.02 | 30756025 (gpu-0003, gpu8_medium), 30756026 (gn-0018, gpu4_medium), 30756027 (gn-0023, gpu4_long) | 5.0M / 3.0M / 5.0M |

- 5M steps, 5 environments, V100-SXM2-16GB, one Slurm segment each (no resume). Commit `b58b7ce`
  (tree in `commits.txt`), trained from read-only snapshots `<run>/source` (`source.sha256`) made from
  detached worktrees `worktrees/aux-b58b7ce` / `auxm-b58b7ce`; submit script `scripts/submit-telaux-b58b7ce.sh`
  (study/lanes.sh, `--val-sample --keep-val-weights --eval-sharding episode`). Each run dir keeps recipe.json,
  command, device, assets.sha256, segments, train.jsonl and val-*.json/.pth.
- In-run validation = `val_telephone` (500 episodes, sampled T=1); best.pth = highest in-run val SPL
  (verified tensor-equal to the named val checkpoint). Per-1M-step mean train metrics (policy/value/aux
  loss, entropy, success) and the val curve are in `results.json`.
- Environment: `study/runtime.sh` -> `envs/habitat017-pytorch241-v1` (versions in
  `reports/v1.0.0/reproduction/shared-environment/`).

## Evaluation (sampled T=1, eval seed 2027, 4 workers, all episodes)
Code snapshots `runs/diag-decoding-v1/source-{replica,mp3d}-b58b7ce` (manifest sha256 `20a20c5a…f23085`, checked by each script).

| Group (`runs/diag-loc-v1/`) | What | Jobs (node) |
| --- | --- | --- |
| `valtel-b58b7ce` | incumbent multi-sound configs on `val_telephone` (+ none; Replica k=1.65 arm) | Replica 30755980-82 (gpu-0003, gpu-0002, gn-0018), k 30756219-21 (gn-0005, gpu-0003, gpu-0002); MP3D 30757777/79/81 (gn-0005, gn-0014, gpu-0002); 30755983-85 failed at start (wrong snapshot, no results) |
| `valtelaux-b58b7ce` | telephone models, arms Replica none / b1 / comb, MP3D none / final | MP3D 30766938-40 (gpu-0003, gn-0015, gpu-0004); Replica 30766941-43 (gn-0005) |
| `testtelaux-b58b7ce` | `test_telephone`, none + selected arm, once | MP3D 30770890-92 (gpu-0004, gn-0005, gn-0008); Replica 30776577-79 (gn-0005) |

Arms: b1 = belief d0.85 r0.3 handover 1 m, STOP gate 0.5; comb = belief d0.85 r0.3 handover 0.5 m, STOP gate 0.5,
robust likelihood, goal heads of the other two telephone seeds; MP3D final = belief d0.85 r0.3 handover 3 m, engage after 20.
Paired comparisons: `scripts/compare-telaux.py` (episode-paired bootstrap, 2000 resamples, rng 0).

## Results (SPL; SR in brackets; 3 seeds)
| | Replica val | Replica test | MP3D val | MP3D test |
| --- | ---: | ---: | ---: | ---: |
| incumbent (multi-sound model, localise-then-plan) | 71.9 | 79.7 (89.2) | 76.5 | 77.4 (97.8) |
| telephone model, policy alone | 75.5 | 75.4 (96.5) | 69.9 | 64.4 (80.0) |
| telephone model + b1 | 82.7 | — | — | — |
| **telephone model + selected arm** (Replica comb, MP3D final) | **82.9** | **87.3 (99.9)** | **78.2** | **77.2 (99.2)** |
| selected vs incumbent, paired [95% CI] | +11.0 [+9.5, +12.4] | +7.6 [+6.4, +8.8] | +1.7 [+0.6, +2.9] | −0.2 [−0.9, +0.5] |

Selection rule (pre-registered): highest mean `val_telephone` SPL among {incumbent, rescaled incumbent, telephone
arms}; test once. Selected: Replica comb (b1 82.7 within 0.2), MP3D final. Heard-column candidates compared on
`val_telephone`: Replica 4 (incumbent, k=1.65, tel b1, tel comb; tel none is the control), MP3D 2.
The training pipeline also wrote a policy-only `test-sampled-telephone` inside each run dir; it was not read before selection.

## Retention
Training runs are formal: after 2026-12-13 keep best.pth (and last.pth if different) weights only + logs/records;
drop resume-*.pth and non-best val-*.pth.

## After the test (2026-12-10 02:50-03:20, validation only, not tested)
- Exploratory ceilings on Replica `val_telephone` (`scripts/diagtel-b58b7ce.sh`, jobs 30776993-95): comb 82.9 (SR 96.5);
  planner to the TRUE source on the agent's own map 92.7; true source + simulator navigation graph 98.6.
  Localisation costs ~10 SPL, own-map paths ~6.
- Round 2 (pre-registered, `scripts/valtelr2-7d3f03d.sh`, commit 7d3f03d, snapshot source-replica-7d3f03d, jobs 30777190-98):
  fit = robust likelihood refitted on the telephone comb val aux rows (`study/robust_fit.py`,
  `scripts/robust-fit-valT-telaux.json`, sha256 4302fa74…; far bins: median bearing error ~79 deg, outlier weight 0.87-0.93)
  -0.26 [-0.78, +0.24]; obstacle cost 4: +0.50 [-0.04, +1.07]; obstacle cost 16: -0.21 [-0.68, +0.23].
  Rule (CI lower bound > 0) not met -> nothing tested; heard column unchanged.

## Round 4 (2026-12-10): wall edges in the planner's map (commit 011745f) — adopted for Replica heard

Diagnosis (val only): with the TRUE source, own-map planning 93.0 vs nav-graph 98.6 SPL (seed 101); traces of the 16 worst
episodes show out-and-back detours (walls stand on edges between nodes and marked no cell). `--edge-cost C`: a depth obstacle
point within 0.3 cell along / 0.25 cell across of an edge midpoint marks that edge; crossing a marked, never-walked edge costs C.
Step A (true-goal val, seed 101): C=4 94.6 (+1.59 [+0.85,+2.40]), C=16 94.3, C=64 93.0 -> C=4. Step B (candidate #9 for this
column): comb + edge cost 4 on val_telephone 83.9/84.2/84.3 vs comb 83.0/82.5/83.2, pooled +1.24 [+0.67,+1.82] -> rule met.
Test once (test_telephone, 3 x 1000): 88.64/88.11/88.50, mean 88.42 (SR 99.9) vs comb 87.28; +1.14 [+0.77,+1.56].
Round 3 (heterogeneous aux heads, commit 48f4740) failed on val (-1.38 [-2.11,-0.63]), not tested.
RIR QC: only val apartment_2 (south) has direct-sound left/right inconsistent with geometry (rir-qc-train-val.json).

## Round 5 (2026-12-10): wall-strength edge costs (commit e884753) — rejected on validation

`--edge-strong N 16` with `--edge-cost 4`: edges with >= N obstacle points in one frame cost 16, others 4. True-goal val
(seed 101): N=6 95.27 vs edge4 94.56, +0.71 [+0.06,+1.33] (N=20 +0.67). In the full heard agent on val_telephone (candidate #10):
82.6/82.6/82.5 vs edge4 83.9/84.2/84.3, pooled -1.57 [-2.25,-0.86] -> not tested. Reading: with a noisy belief target, higher
wall costs commit the planner to long detours towards wrong targets; true-goal gains do not transfer to changes that raise commitment.

## Round 6 (2026-12-10): wall edges (--edge-cost 4, not re-tuned) on the other columns (commit 011745f)

Per column vs its current config on validation (3 seeds, pooled episode-paired bootstrap): Replica unheard (val_multiple_unheard)
+1.06 [+0.11,+1.98] -> adopted, test once (test_paired_unheard): 89.77/90.67/90.26 = 90.23 (SR 97.4) vs 89.93, +0.30 [-0.29,+0.93]
(not separable from noise); MP3D heard +0.62 [-0.20,+1.45] and MP3D unheard +0.59 [-0.50,+1.67] -> not adopted, not tested.
Talk: ablation figure's last Replica step uses the final config (90.2, +12.2); results slide 90.2, KPI +160% vs AV-Nav.

## Round 7 (2026-12-10): in-place 360° depth scan before paths through unseen cells (commit 30824fd) — rejected on validation

Clean-val breakdown motivated it: planning loss ~4.5 SPL, 99% in 84/434 episodes, growing with distance (optimistic paths
through unseen cells into dead ends; 90° HFOV). `--scan-radius R`: when the planned path crosses a cell depth never saw, turn in
place (90° turns: steps, no SPL path length) until all four headings were seen at this cell, unless a fully scanned cell lies
within Manhattan distance < R. Step A (true-goal val, seed 101, vs edge4 94.45): R=1 +0.41 [-0.24,+1.06]; R=3 +0.97
[+0.39,+1.58] (SNA 83.0 -> 63.8, steps 23 -> 30); R=6 +0.48 [-0.21,+1.17] -> R=3. Step B (candidate #11 for this column):
comb + edge4 + scan3 on val_telephone 84.2/83.6/84.0 vs edge4 83.9/84.2/84.3, pooled -0.20 [-0.88,+0.45] -> not met, not tested;
SNA 72.5 -> 55.6, mean steps 51 -> 62. Per scene: frl_apartment_5 +0.8, room_2 +1.5, apartment_2 -1.1, office_3 -3.1.
Second time (after round 5) a true-goal planning gain did not transfer: with a wrong belief target the scan spends steps
around the wrong place, and SR drops slightly (seeds 202/303: 7 new failures vs 4/3 fixed).

## Status after round 7: explored dimensions for Replica heard (test 88.42 vs TDGP 89.2)

Clean val (south apartment_2 excluded, seed 101): policy alone 81.4, localise-then-plan 90.4, same with the true source 94.8,
true source + simulator graph 99.3. Every lever below was pre-registered on validation; none of rounds 2/3/5/7 passed.
- Training budget: val SPL flat from 3M to 5M steps on all three seeds (0.73-0.76) -> longer training not indicated.
- Localisation (the ~4.4 SPL gap, mostly unseen-scene acoustics in apartment_2 north): stand-alone localiser incl. MP3D
  training scenes (gate not met, -3%/-8% far-band error), path-bearing targets, robust/calibrated likelihood, likelihood
  refit, 3-model goal-head ensemble (single 82.9 vs comb 83.0), heterogeneous multi-sound heads (-1.38) -> closed.
- Planning (the ~4.4 SPL own-map vs graph gap): obstacle cost, wall edges (adopted, +1.14 test), wall-strength edges (-1.57),
  in-place scan (-0.20). Twice a true-source gain failed to transfer: with a wrong belief target, a planner that commits harder
  or spends steps looking around loses more than it gains.
Acoustic (EQ-type) augmentation was considered and dropped: the localiser's inputs are interaural ratios (per-band ILD,
coherence, cross-spectrum phase; study.features.BinauralCues), which cancel any colouration common to both ears; and the
cue-only offline localiser is also off by ~65 deg beyond 6 m in apartment_2, consistent with sound reaching the agent through
doorways (cues point at the opening, not the source) rather than with overfitting.
Not explored (cost > expected benefit before Dec 22, or protocol risk): retraining the policy with the planner in the loop;
changing the camera (a wider HFOV breaks the benchmark's sensor definition).

## Round 8 (2026-12-10): posterior expected-distance target (commit 56ded80) — rejected on validation

Planner target = the cell minimising expected Euclidean distance to the source under softmax(logp / 3) (3 = member count,
undoing the independent-evidence sum of three correlated heads) instead of the posterior maximum; pre-registered, untuned
(candidate #12). val_telephone 84.0/83.5/84.0 vs edge4 83.9/84.2/84.3, pooled -0.31 [-0.82,+0.19] -> not met, not tested.
Mean per-step target error 1.44 m vs MAP 1.38 m: the posterior is not a hedgeable mixture of modes; its evidence is biased.

## Diagnostic (2026-12-10): aux-head error on policy-driven vs planner-driven trajectories (val seed 101, not a candidate)

`--aux-diag`, arm policy alone vs comb+edge4 (scripts/auxshift-56ded80.sh, cmp-auxshift.py). Median bearing error by true
distance [0,1)/[1,3)/[3,6)/>=6 m: frl_apartment_5 0.6/1.6/2.7/3.4 deg (policy) vs 0.6/1.4/2.8/3.3 (planner); office_3 and room_2
<= 7 deg in both -> no trajectory shift in acoustically consistent scenes. apartment_2: 3.4/20.8/36.8/99.3 vs 44.5/28.3/61.5/98.9
(planner runs spend more steps lost near wrong targets, incl. the anomalous south part). Beyond 6 m the head is at chance in
apartment_2 under both. Planner-in-the-loop fine-tuning is therefore not indicated. Test (descriptive only, final config):
apartment_1 82.9 SPL carries 96% of the test SPL loss (332/347); frl_apartment_4 98.7, office_2 96.2, room_1 98.6, office_1 100.

## Round 9 (2026-12-10): planner only within 6 m of its target (commit 08c0d68) — rejected on validation

`--planner-max-dist 6` (6 m fixed from the diagnostic above, untuned; candidate #13): beyond it the policy acts. val_telephone
83.3/83.2/83.8 vs edge4 83.9/84.2/84.3, pooled -0.71 [-1.42,+0.00], SR 93.6/91.8/94.6 vs ~95.4 -> not met, not tested.
apartment_2 69.3 -> 67.9: the policy is no better than the belief far away; both rely on the same failing far-range cues.

## Status after round 9 (Replica heard)

All of the remaining loss sits in far-range localisation in multi-room apartments (test apartment_1: 96% of the SPL loss; val
apartment_2), where binaural cues point at doorways and the goal head is at chance beyond 6 m. Exhausted on validation, each by
a pre-registered rule: planning on the agent's map (obstacle cost; wall edges adopted; wall strength; in-place scan), the
target taken from the posterior (maximum; expected-distance minimiser), who acts far away (posterior-mass gate; distance gate),
the localisation evidence (stand-alone localiser incl. MP3D scenes; robust/calibrated/refitted likelihood; goal-head ensembles
incl. multi-sound heads), training length (flat 3M-5M), and trajectory shift (none in consistent scenes). What is left needs a
localiser that models propagation through openings, which the 9 Replica training scenes (few multi-room layouts) cannot
supervise; out of scope before Dec 22. Replica heard stays at 88.42 (13 candidates compared on validation, tested 3 times).

## Round 10 (2026-12-10): planner cost of never-seen cells (commit 4ea6567) — stopped at step A

`--unknown-cost U` (default 1.5; free/visited 1, obstacle 8). True-goal val seed 101 with edge4 (94.45): U=1.0 +0.34
[-0.28,+0.97]; U=2.5 -0.56 [-1.22,+0.06]; U=4 -2.42 [-3.39,-1.50]. No U passed the step-A rule -> no full-agent run, not a
candidate. Monotone: optimism about unseen space is right on balance; dead ends are its price, conservatism costs more.

## Round 11 (2026-12-10): level evidence in the belief (commit ea2b07b) — adopted on validation, tested once

Motivation: the goal heads' errors correlate across seeds (0.86-0.89), so a decorrelated cue is needed. Model: per-step broadband
level L_i at visited place p_i, L_i = a - 20 alpha log10(max(|p_i - c|, 0.5 m)) + N(0, sigma^2), unknown source level a profiled
out, belief decay 0.85 on the weights. Fit on TRAINING scenes only (360 train_telephone episodes, 40/scene, rng 0, comb+edge4
seed 101 traces; scripts/fit_level.py -> level_fit_train.json): alpha 0.694, sigma 3.63 dB, lag-1 residual correlation 0.75,
sigma_eff = sigma sqrt((1+rho)/(1-rho)) = 9.71 dB (pre-registered), within-episode R2 0.57 (apartment_0 alpha 1.06, R2 0.64).
Candidate #14 (`--level-model 0.694 9.71`): val_telephone 84.7/84.1/84.6 vs edge4 83.9/84.2/84.3, pooled +0.35 [+0.09,+0.65],
SNA 72.5 -> 73.1 -> rule met. Test once (test_telephone 3 x 1000): 88.57/88.44/88.69 = 88.56 (SR 99.9, SNA 77.0) vs 88.42,
+0.15 [-0.04,+0.35] (not separable from noise); apartment_1 82.9 -> 83.1. Descriptive val check (scripts/val_level_fit.py):
the level law fails in apartment_2 (R2 0.01-0.04) and holds in frl_apartment_5 0.70, office_3 0.46, room_2 0.44.
Replica heard final: 88.56 (14 candidates compared on validation, 4 configurations tested), TDGP 89.2.

## Round 12 (2026-12-10): attenuation slope profiled per cell (commit 6fa59c3) — rejected on validation

`--level-alphas 0.4 0.55 0.7 0.85 1.0` (range of per-scene alphas on the 9 training scenes; sigma 9.71 unchanged; candidate #15)
vs the round-11 config: val_telephone 84.4/84.2/84.5 vs 84.7/84.1/84.6, pooled -0.08 [-0.34,+0.18] -> not met, not tested.

## Diagnostic (2026-12-10): fitting the level sigma on training scenes (commit 01b770e) — uninformative, line closed

Round-11 config on the 360 training-scene episodes, per step log p(true source cell) under the full belief for level sigma in
{0 (no level term), 3..30}: mean -1.382 at 0, -1.468 at 3, -1.388 at 10, -1.383 at 30 (monotone towards "no level term");
steps >= 6 m: -3.504 for every sigma (mostly the first steps of an episode, before two level readings exist). On training
scenes the goal heads are in-distribution (3-9 deg bearing error), so the level cue has nothing to add there and the
training scenes cannot calibrate its weight for unseen layouts. Pre-registered rule asked for sigma* outside [7,13];
sigma* = 0 only reproduces the round-4 config, so no candidate. The weight would have to be tuned on validation; not done.

## Round 13 (2026-12-10): heavier level evidence (snapshot ea2b07b) — stopped on validation half A

Hypothesis: sigma 9.71 underweights the level cue where the goal heads fail. sigma 4 and 6 (candidates #16/#17) vs the round-11
config, selection on the fixed half A of val_telephone (sha256(scene|episode) even, 750 episode-seeds): sigma 4 -0.84
[-1.67,-0.13], sigma 6 -0.06 [-0.44,+0.36] -> neither better, stopped before half B; not tested. More level weight hurts:
where the heads fail (apartment_2) the level law fails too (val R2 0.01-0.04), so the two cues do not rescue each other.

## Diagnostic (2026-12-10): would a path-bearing goal head pay off? (commit c8844d9, privileged, val seed 101) — no

Gate before spending ~30 GPU-hours on retraining the goal head to predict the direction along the walkable path (the doorway
problem). Round-11 config; while the belief target is > 6 m away, steer instead to the true shortest-path point 4 m ahead with
N(0, N deg) bearing noise drawn independently per step. N=45 (the offline path head's error beyond 6 m in apartment_2):
84.73 -> 85.87, +1.14 [-0.08,+2.48] (apartment_2 +3.6, frl_apartment_5 -0.9); N=0 (noiseless path, ceiling): +2.69
[+1.16,+4.30] (apartment_2 +6.8). Pre-registered rule (N=45 CI lower > 0) not met, and independent per-step noise is
optimistic (the real heads' errors are systematic and correlated over steps), so a path-bearing head is not trained.
Even perfect far-range path knowledge is worth ~+2.7 on val; a learnable version with realistic error is not separable from 0.

## Round 14 (2026-12-10): denser depth projection for the planner (commit 45b961c) — stopped at step A

`--depth-stride K` (default 4: every 4th depth pixel). True-goal val seed 101 with edge4 (94.45): K=2 -0.05 [-0.71,+0.58],
K=1 -0.32 [-1.14,+0.47] -> no K passed; not a candidate. The planner's map resolution is not the bottleneck.

## Considered and not run (2026-12-10): acting with the stronger no-goal-head policy

The heard ladder shows the goal-head policy alone below the policy without the head on TEST (75.4 vs 82.1), so acting with the
latter while taking goal heads from the former looked attractive. Not run: the motivation comes from test numbers (selection
leakage), the two policies are equal on validation (best val SPL 0.744/0.773/0.765 vs 0.751/0.764/0.748), and the policy acts on
only 8-10% of steps in the adopted config (planner the rest; 7-10 policy steps per episode in apartment_2, ~1.5 elsewhere).

## Diagnostic (2026-12-10): does the goal head point along the walkable path at far range? (commit cb758ad, privileged) — no

Round-11 config, val seed 101, --aux-diag --log-path: median error of the acting goal head's bearing against the straight-line
source direction / the true path point 2 m ahead / 4 m ahead. apartment_2 >= 6 m: 101.6 / 72.2 / 81.9 deg (chance = 90);
3-6 m: 66.5 / 77.4 / 69.8. frl_apartment_5 >= 6 m: 3.3 / 21.4 / 12.1 (straight line wins clearly). Gate for a geodesic-aware
belief likelihood (path4m <= 0.6 x straight in apartment_2 >= 6 m) not met: where the head fails it carries no usable
direction at all, neither to the source nor along the path, so no reinterpretation of its output can recover it.

## Round 15 (2026-12-10): source-location prior by distance from the start (commit c28b341) — rejected on validation

18th candidate for this column. Round-11 config plus `--belief-prior`: a log-density over the straight-line distance between
the start and the source, fitted on `train_telephone` episodes only (`scripts/fit_prior.py` ->
`scripts/distance_prior_train.json`, sha256 9bb71927...), added to every belief cell's log-posterior. Nothing tuned on
validation. `val_telephone` (500 episodes, sampled T=1, seed 2027), episode-paired bootstrap pooled over seeds 101/202/303:
SPL 84.47 -> 84.27, -0.21 [-0.64, +0.21] -> rule (CI lower > 0) not met; not tested. Per scene: apartment_2 69.7 -> 69.4,
frl_apartment_5 97.4 -> 97.3, office_3 94.7 -> 93.1, room_2 96.6 -> 96.8. A prior on where sources usually lie does not
help where the evidence fails (apartment_2); the error there is not a mis-weighted distance but missing direction evidence.
(The first submission, commit 115a9dc, crashed in the smoke on a function-local `import hashlib`; fixed in c28b341.)

## Round 16 (2026-12-10): Gaussian prior on the episode source level (commit 1711499) — rejected on validation

19th candidate for this column. The round-11 level term profiles the unknown source level a out, so only level differences
between visited places count. In the heard task the sound is always the telephone, and on 360 training episodes the fitted a
varies by only 2.74 dB (mean 0.16 dB; `scripts/fit_a_prior.py` -> `scripts/level_a_prior_train.json`, sha256 ea2213a7...;
raw spread, so a deliberately wide prior). `--level-a-prior 0.16 2.74` marginalises a under N(mu, tau^2) instead, which adds
-(m_c - mu)^2 / (2 (sigma^2/n + tau^2)) per cell (m_c = decayed mean of L_i + 20 alpha log10 d_ic, n = decayed count;
checked against numerical integration: equal up to a cell-independent constant). Nothing tuned on validation.
`val_telephone`, pooled over seeds 101/202/303: SPL 84.47 -> 84.40, -0.09 [-0.57, +0.32] -> rule not met; not tested.
Per scene: apartment_2 69.7 -> 69.8, frl_apartment_5 97.4 -> 97.2, office_3 94.7 -> 92.1 (n=54), room_2 96.6 -> 96.5.
Absolute level adds nothing the goal heads' distance output does not already carry. Snapshot made with `git archive` (the
repo has core.sparseCheckout=true, so a fresh worktree lacks files); file list identical to the round-15 snapshot.
