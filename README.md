# SoundSpaces AudioGoal on Replica

## Reproduce

Run from the repo root on the original A100 Slurm cluster with the [Replica data, encoders, and environment prepared](study/README.md#cluster-setup).

```bash
export PATH="/cm/shared/apps/slurm/current/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1
root=/gpfs/scratch/th3482/projects/soundspaces_avnav
id="repro-$(date -u +%Y%m%dT%H%M%SZ)"
worktree="$root/worktrees/$id"
runs="$root/runs/$id"

mkdir -p "$root/worktrees"
git worktree add --detach "$worktree" ff293140cc5237d4d8d5ca192dc21a9e9a1ef802
python3 -m study.submit_matrix --worktree "$worktree" --runs "$runs" \
  --gpu a100 --forecast study/results/v1.0.0/a100-forecast.json
```

This submits 18 jobs. Each job trains, selects its best checkpoint, and runs both tests. After the jobs finish, aggregate the results.

```bash
jobs=$(cut -f1 "$runs"/*/slurm-segments.tsv | sort -u | paste -sd, -)
sacct -X -nP -j "$jobs" -o JobIDRaw,ElapsedRaw,AllocTRES%180 > "$runs/accounting.tsv"
python3 -m study.summarize --runs "$runs" --accounting "$runs/accounting.tsv" \
  --out "$runs/results.json"
```

## Experiments

- **Baseline** uses RGB-D and binaural spectrogram CNNs, a GRU, and PPO. Four variants each change one component. The combined variant applies all four.
- **Training** uses 4,999,500 environment transitions per run and seeds 101, 202, and 303. Checkpoints are selected by SPL on 500 unseen-sound validation episodes.
- **Testing** uses the same 1,000 episode geometries in both splits on held-out Replica scenes. Heard uses training sounds. Unheard uses held-out sounds. [Split manifest](splits/v1.0.0/manifest.json)

## Results

| Configuration | Heard SPL | Unheard SPL | Unheard Δ vs. baseline | A100 GPU-hours / run |
| --- | ---: | ---: | ---: | ---: |
| PPO baseline | 33.61 ± 0.76 | 25.12 ± 1.66 | — | 4.49 |
| Frozen DINOv2 vision + depth CNN | 32.66 ± 2.10 | 23.01 ± 1.86 | −2.11 ± 0.68 | 7.28 |
| Frozen WavJEPA-Nat audio | **35.55 ± 0.35** | **31.03 ± 1.16** | **+5.91 ± 1.14** | 15.64 |
| 32-step Transformer memory | 28.69 ± 0.77 | 19.89 ± 0.63 | −5.22 ± 1.16 | 5.53 |
| Behavior cloning + PPO | 32.27 ± 0.95 | 20.59 ± 1.57 | −4.53 ± 1.97 | 4.54 |
| All four changes | 20.29 ± 0.73 | 16.17 ± 0.18 | −8.95 ± 1.61 | 20.42 |

SPL is path-length-weighted success on a 0–100 scale. Values are mean ± sample SD across three seeds. GPU-hours include training and evaluation.

**WavJEPA improved unheard SPL in all three seeds.** The combined policy was 8.04 SPL points below the additive prediction on heard sounds and 3.00 below on unheard sounds. [Metrics JSON](study/results/v1.0.0/results.json) · [Validation curves](study/results/v1.0.0/validation-spl.png)

Built on [SoundSpaces v0.1.2](https://github.com/facebookresearch/sound-spaces/blob/66563626acc141a636699394c2b1731ffa685704/README.md) and Habitat 0.1.7. [License](LICENSE)
