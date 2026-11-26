# SoundSpaces AudioGoal on Replica

We are testing which changes help an embodied agent navigate to a sound source. The Replica study compares four single changes to an RGB-D and binaural-audio PPO baseline, then evaluates all four changes together.

## Current progress

As of November 26, 2026, all 18 runs in the six-configuration Replica study have completed training and testing. Each run used 4,999,500 environment transitions, with seeds 101, 202, and 303 shared across configurations. Checkpoints were selected by SPL on 500 validation episodes with unseen sounds.

The heard and unheard tests share 1,000 starts, headings, and goals across five held-out scenes. The heard test uses sound identities from training. The unheard test uses a separate pool of sounds. [Test split manifest](splits/v1.0.0/manifest.json)

## Current test results

| Configuration | Heard SPL | Unheard SPL | Unheard Δ vs. baseline | A100 GPU-hours per seed |
| --- | ---: | ---: | ---: | ---: |
| RGB-D and binaural CNNs, GRU, PPO | 33.61 ± 0.76 | 25.12 ± 1.66 | — | 4.49 |
| Frozen DINOv2 vision with a depth CNN | 32.66 ± 2.10 | 23.01 ± 1.86 | −2.11 ± 0.68 | 7.28 |
| Frozen WavJEPA-Nat binaural audio | **35.55 ± 0.35** | **31.03 ± 1.16** | **+5.91 ± 1.14** | 15.64 |
| 32-step causal Transformer memory | 28.69 ± 0.77 | 19.89 ± 0.63 | −5.22 ± 1.16 | 5.53 |
| Behavior cloning + PPO | 32.27 ± 0.95 | 20.59 ± 1.57 | −4.53 ± 1.97 | 4.54 |
| All four changes | 20.29 ± 0.73 | 16.17 ± 0.18 | −8.95 ± 1.61 | 20.42 |

SPL measures success weighted by path length, shown on a 0–100 scale. Values are means ± sample standard deviations across the three seeds. Deltas pair each run with the baseline from the same seed. GPU-hours include training, validation, and testing. The results file also includes success, success weighted by action count (SNA), and final distance to the goal. [Results JSON](study/results/v1.0.0/results.json)

- **Audio produced the clearest gain.** WavJEPA-Nat increased unheard-sound SPL in all three seeds. Mean success rose from 26.83% to 34.90%, at about 3.5× the baseline GPU cost.
- **The combined effects fell below the additive reference.** The combined policy scored 8.04 SPL points below the prediction from adding the four individual changes on heard sounds, and 3.00 below it on unheard sounds. This comparison measures the interaction of the four changes as a group.

## Validation curves

![Validation SPL versus environment transitions. Lines show means across three seeds and shading shows one sample standard deviation.](study/results/v1.0.0/validation-spl.png)

## Code and provenance

The experiment commit is `ff293140cc5237d4d8d5ca192dc21a9e9a1ef802`. The implementation builds on SoundSpaces v0.1.2 and Habitat 0.1.7. [Study workflow](study/README.md) · [Versioned results](study/results/INDEX.md) · [Upstream SoundSpaces](https://github.com/facebookresearch/sound-spaces/blob/66563626acc141a636699394c2b1731ffa685704/README.md) · [License](LICENSE)
