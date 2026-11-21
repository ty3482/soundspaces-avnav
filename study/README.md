# Replica AudioGoal study

This study starts from SoundSpaces v0.1.2. It retains the discrete Replica
navigation graph, simulator rewards, CNNs, GRU, and PPO implementation. The
six variants are baseline, vision, audio, memory, training, and combined.

## Inputs and preparation

Run the preparation shell scripts on Slurm from the repository root.
stage_data.sh publishes the Replica archives under data/replica-v1 in
project scratch. The local data link points at that version. build_env.sh
and finish_env.sh provision the isolated Python 3.8 prefix for Habitat-Sim
0.1.7 and CUDA PyTorch.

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
with JobIDRaw, ElapsedRaw, and AllocTRES fields. It checks paired episode
coverage and reports matched seed differences and allocated GPU-hours.

study.report generates the English report, editable PPTX, and PDF with
python-pptx 1.0.2 and reportlab 4.2.5. study.demo takes a completed baseline
and combined run and writes a synchronized trajectory video with separate
binaural audio tracks.
