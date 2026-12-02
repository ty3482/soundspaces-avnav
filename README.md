# SoundSpaces AudioGoal on Replica: what actually limits the agent?

**Question (proposal).** The AV-Nav agent (RGB-D CNN + binaural-spectrogram CNN → GRU → PPO) must walk to an invisible sound source and stop on it. Which part limits it — seeing, hearing, memory, or training — and do modern replacements (frozen DINOv2/CLIP, frozen WavJEPA/GRAM, Transformer memory, imitation pretraining) help?

**Answer.** None of the proposed modern swaps beats the plain baseline once evaluation is fair. The two real bottlenecks are **action decoding** and **sound-specific hearing**; fixing them gives +15 (heard) / +25 (unheard) SPL over the original protocol.

## Key findings

1. **Evaluation decides the ranking.** Greedy (argmax) actions loop until the 500-step limit (60–70% of episodes); upstream-style sampling (T=1) loses ≈20 SPL to random detours. Sampling at **temperature 0.5** (chosen on validation) is best: baseline 55.6→67.8 heard, 44.7→53.7 unheard, with no retraining. The earlier "WavJEPA helps" (greedy) and "PPO entropy 0.10 helps" results were decoding effects.
2. **Proposal swaps: no gain.** Vision (DINOv2 CLS/patch, CLIP), memory (2-layer GRU, GTrXL), imitation (BC, DAgger), frozen audio encoders (WavJEPA, GRAM-T) and their combinations are equal to or worse than the baseline; GTrXL is significantly worse. The goal is invisible, so vision only helps avoid obstacles.
3. **The bottleneck is generalising to new sounds.** Unheard episodes fail twice as often (31% vs 14%), and most unheard failures end within 1.5 m of the goal. Linear probes show the trained CNN *does* encode direction and distance for new sounds, but in a **sound-specific** way (distance R² 0.8 heard → below 0 unheard). Random source gain (±12 dB) does not fix it, so unknown loudness is not the main cause.
4. **Fix: source-invariant binaural cues.** Replacing the spectrogram CNN with per-band interaural level difference, interaural coherence and phase difference computed from the waveform (`aud_binaural`) gives **+16.4 unheard SPL (significant, all 3 seeds)**, success 69%→85%, and removes the heard/unheard gap (70.5 vs 70.1).
5. **Longer training overfits** the 9 training scenes / 73 sounds: validation peaks at 3–6M steps and declines up to 15M.
6. **Validation is a weak selector** (4 scenes, 11 unseen sounds): it repeatedly ranked frozen encoders above the baseline while test disagreed. All claims above use test results.

## Results (test SPL, 0–100, mean of 3 seeds, 5M steps, temperature chosen on validation)

| Configuration | Heard | Unheard | Δ vs. baseline (H / U) |
| --- | ---: | ---: | ---: |
| Baseline AV-Nav (T=0.5) | 67.8 | 53.7 | — |
| **Binaural cues only** (`aud_binaural`) | 70.5 | **70.1** | +2.7 / **+16.4\*** |
| CNN + binaural cues (`aud_cnn_binaural`) | **72.7** | 64.1 | +4.8 / **+10.4\*** |
| Frozen GRAM-T audio | 67.2 | 53.6 | −0.6 / −0.1 |
| Frozen WavJEPA tokens | 61.8 | 55.6 | **−6.1\*** / +1.9 |
| PPO entropy 0.10 | 64.6 | 53.5 | −3.3 / −0.2 |
| 2-layer GRU memory | 64.2 | 51.3 | −3.6 / −2.4 |
| Frozen DINOv2 patch vision | 61.2 | 45.9 | −6.6 / −7.8 |
| GTrXL memory | 56.1 | 37.9 | **−11.8\*** / **−15.8\*** |
| *Baseline, original sampling (T=1)* | 55.6 | 44.7 | |
| *Baseline, greedy* | 35.2 | 26.5 | |
| *Official AV-Nav `unheard.pth` (T=1 / T=0.5)* | 58.6 / 64.0 | 35.4 / 40.2 | |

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

Analysis tools: `study/probe_audio.py` (linear probes), `study/make_val_heard.py` (heard-sound validation split), `study/check_binaural.py` and `study/check_gain_aug.py` (feature checks). The original greedy 18-run matrix is [v1.0.0](study/results/v1.0.0/results.json) (commit `ff29314`).

Built on [SoundSpaces v0.1.2](https://github.com/facebookresearch/sound-spaces/blob/66563626acc141a636699394c2b1731ffa685704/README.md) and Habitat 0.1.7. [License](LICENSE)
