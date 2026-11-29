# Replica AudioGoal study

This study starts from SoundSpaces v0.1.2. It retains the discrete Replica
navigation graph, simulator rewards, CNNs, GRU, and PPO implementation. The
six variants are baseline, vision, audio, memory, training, and combined.

## Cluster setup

Run from the repository root on the original Slurm cluster. This setup
populates the scratch inputs used by the frozen experiment commit. It uses
Python 3.8, Habitat-Sim 0.1.7, and PyTorch 2.4.1 with CUDA 12.4. The scripts
use this cluster's scratch paths, Slurm partitions, and NVIDIA EGL libraries.

```bash
(
  set -euo pipefail
  export PATH="/cm/shared/apps/slurm/current/bin:$PATH"
  root=/gpfs/scratch/th3482/projects/soundspaces_avnav
  env_dir="$root/envs/habitat017-pytorch241-v1"
  data_dir="$root/data/replica-v1"
  cache="$root/data/observations-habitat017-v1"
  mkdir -p "$root/logs"
  cpu=(sbatch --wait -p cpu_long -c 8 --mem=24G -t 12:00:00)

  [[ -f "$data_dir/.READY" ]] ||
    "${cpu[@]}" -o "$root/logs/stage-data-%j.log" study/stage_data.sh
  [[ -e data || -L data ]] || ln -s "$data_dir" data
  [[ "$(readlink -f data)" == "$data_dir" ]]

  [[ -f "$env_dir/.READY" ]] ||
    "${cpu[@]}" -o "$root/logs/build-env-%j.log" study/build_env.sh
  [[ -f "$env_dir/.STUDY_READY" ]] ||
    "${cpu[@]}" -o "$root/logs/finish-env-%j.log" study/finish_env.sh
  [[ -f "$env_dir/.FROZEN" ]] ||
    "${cpu[@]}" -o "$root/logs/freeze-env-%j.log" study/freeze_env.sh
  "${cpu[@]}" -o "$root/logs/stage-encoders-%j.log" \
    --wrap='bash study/stage_weights.sh && bash study/adapt_wavjepa.sh'
  [[ -f "$cache/.READY" ]] ||
    sbatch --wait -p a100_short,a100_long --gres=gpu:a100:1 -c 10 --mem=12G \
      -t 12:00:00 -o "$root/logs/cache-replica-%j.log" study/cache_job.sh
)
```

The fixed heard and unheard test splits are included in this repository.
For a different cluster, adapt the scratch and Slurm paths in the study
scripts and use an A100 partition with the system NVIDIA EGL provider.

stage_weights.sh and adapt_wavjepa.sh pin and verify the frozen backbone files.
The audio adaptation postpones type annotation evaluation for Python 3.8.
Its weights remain in the original immutable model snapshot.

cache_job.sh generates RGB and depth at four headings for each node of all
18 Replica graphs. The render process uses the system NVIDIA EGL provider.
One process renders each scene. The official depth-and-audio checkpoint
provides a sanity check on the telephone task. Policy weight loading checks
all keys and tensor shapes.

prepare_splits.py validates sound membership and publishes the paired test
files. splits/LATEST resolves to the current version. The heard test uses
sounds from the official training pool. The unheard test uses the official
test pool. The episode geometry is identical.

## GPUs and reproducibility

probe.py checks the Transformer window in batched and sequential use and
tests WavJEPA valid tokens against the original masked attention. Run
smoke_job.sh to time the real training and validation route.
resume_smoke.sh compares step-level hashes of samples and RNG state between
uninterrupted training and a fresh-process resume.

Use forecast.py on the completed throughput smoke to select a common step
budget. Run freeze_env.sh on CPU to record and verify the exact environment
content, Conda manifest, and pip manifest. Commit the accepted code and
create a detached worktree on scratch. submit_matrix.py starts one Slurm
job per variant and seed. Each job copies the commit into a read-only run
snapshot and reexecutes from the snapshot.

Training is single-GPU with five environments, 150 transitions per
environment per update, four PPO epochs, and one minibatch per PPO epoch.
The BC arm uses roughly one tenth of its budget for expert transitions and
one supervised pass over them. All remaining transitions use the same PPO
recipe. Training logs local transition-weighted losses and selects the best
checkpoint by unheard validation SPL. Final evaluation uses greedy actions
on both paired lists.

## Results

study.summarize reads the completed runs and a pipe-delimited Slurm export
with JobIDRaw, ElapsedRaw, and AllocTRES fields. It verifies the complete
episode and sound assignments against the split hashes, recomputes four
episode-level metrics, and reports matched seed differences and allocated
GPU-hours.

study.report generates the English report, editable PPTX, and PDF with
python-pptx 1.0.2 and reportlab 4.2.5. study.demo takes a completed baseline
and combined run and writes a synchronized trajectory video with separate
binaural audio tracks.

The published delivery bundles the report, slide deck, validation figure,
result JSON, demo, and one reproduction archive per completed run. Start
with the version selected by the project's `reports/LATEST` link. Each
archive records the source commit and tree, Slurm segment, exact environment
and asset identifiers, run recipe, command, loss trace, and weight hashes.
The separate checkpoint audit records strict loading and tensor equality
with the final continuation state. The retention receipt records the
final weight paths and their SHA-256 hashes after cleanup.

See the [reproduction commands](../README.md#reproduce) for the original
18-run campaign and aggregation.
