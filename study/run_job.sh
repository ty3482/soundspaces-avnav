#!/usr/bin/env bash
set -euo pipefail
scratch=/gpfs/scratch/th3482/projects/soundspaces_avnav

if [[ $1 == --resume ]]; then
  shift
  run_dir=$1
  shift
  test ! -f "$run_dir/.COMPLETE"
  exec 9>"$run_dir/.job.lock"
  flock -n 9
  (cd "$run_dir/source"; sha256sum -c --quiet "$run_dir/source.sha256")
  exec bash "$run_dir/source/study/run_job.sh" --from-snapshot "$run_dir" "$@" --resume
elif [[ $1 != --from-snapshot ]]; then
  worktree=$1
  run_dir=$2
  shift 2
  mkdir -p "$run_dir"
  exec 9>"$run_dir/.job.lock"
  flock -n 9
  test ! -e "$run_dir/source"
  test -z "$(git -C "$worktree" status --porcelain=v1 --untracked-files=all)"
  if git -C "$worktree" symbolic-ref -q HEAD; then
    echo 'Submit from the detached worktree' >&2
    exit 1
  fi
  commit=$(git -C "$worktree" rev-parse HEAD)
  tree=$(git -C "$worktree" rev-parse 'HEAD^{tree}')
  staging=$(mktemp -d "$run_dir/.source.XXXXXX")
  git -C "$worktree" archive "$commit" | tar -xf - -C "$staging"
  test "$(git -C "$worktree" rev-parse HEAD)" = "$commit"
  test "$(git -C "$worktree" rev-parse 'HEAD^{tree}')" = "$tree"
  test -z "$(git -C "$worktree" status --porcelain=v1 --untracked-files=all)"
  # MP3D replication variants (mp3d_*) use the MP3D data root; everything else Replica.
  if [[ $1 == mp3d_* ]]; then
    ln -s "$scratch/data/mp3d-v1" "$staging/data"
  else
    ln -s "$scratch/data/replica-v1" "$staging/data"
  fi
  (cd "$staging"; find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum) > "$run_dir/source.sha256"
  printf '%s\n%s\n' "$commit" "$tree" > "$run_dir/git-revision.txt"
  cp "$BASH_SOURCE" "$run_dir/batch-script.sh"
  chmod -R a-w "$staging"
  mv "$staging" "$run_dir/source"
  exec bash "$run_dir/source/study/run_job.sh" --from-snapshot "$run_dir" "$@"
fi

shift
run_dir=$1
variant=$2
seed=$3
steps=$4
shift 4
cd "$run_dir/source"
cache="$scratch/data/observations-habitat017-v1"
assets="$scratch/data/encoder_weights"
release="$scratch/data/replica-v1"
if [[ $variant == mp3d_* ]]; then
  cache="$scratch/data/observations-habitat017-mp3d-v1"
  release="$scratch/data/mp3d-v1"
  test "$(readlink data)" = "$release"
fi
env_dir="$scratch/envs/habitat017-pytorch241-v1"
test -f "$release/.READY"
test -f "$cache/.READY"
test -f "$env_dir/.FROZEN"
[[ -z "$(find "$env_dir" -type f -perm /222 -print -quit)" ]]
sha256sum "$env_dir"/{environment.sha256,conda-explicit.txt,pip-freeze.txt} \
  "$release/downloads.sha256" "$cache/observations.sha256" \
  "$cache/egl-runtime.sha256" \
  "$assets"/{dinov2-small-ed25f3a31f01632728cabb09d1542f84ab7b0056,wavjepa-nat-base-15d95ff67fa98117b17e83a1653bbca97877ff6f-py38-v1,gramt-binaural-time-a24b1444d1ad1a06bf1f18a97ea69d88e598b052-py38-v1,clip-vit-base-patch16-57c216476eefef5ab752ec549e440a49ae4ae5f3,repr-tfcnn-nocontrast-f4600dd,repr-tfcnn-contrast-f4600dd,repr-tfcnn-diff-nocontrast-85f7201,repr-tfcnn-diff-contrast-85f7201,repr-tfcnn-nathear-all-contrast-e5e0968,repr-tfcnn-nathear-inv10-22a8dd4}/SHA256SUMS \
  splits/LATEST/manifest.json > "$run_dir/assets-$SLURM_JOB_ID.sha256"
if [[ -f "$run_dir/assets.sha256" ]]; then
  cmp "$run_dir/assets.sha256" "$run_dir/assets-$SLURM_JOB_ID.sha256"
else
  cp "$run_dir/assets-$SLURM_JOB_ID.sha256" "$run_dir/assets.sha256"
fi
printf '%s\t%s\t%s\n' "$SLURM_JOB_ID" "$SLURMD_NODENAME" "$SLURM_JOB_PARTITION" >> "$run_dir/slurm-segments.tsv"
printf '%q ' bash "$BASH_SOURCE" --from-snapshot "$run_dir" "$variant" "$seed" "$steps" "$@" > "$run_dir/command-$SLURM_JOB_ID.txt"
printf '\n' >> "$run_dir/command-$SLURM_JOB_ID.txt"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader > "$run_dir/device-$SLURM_JOB_ID.txt"
if [[ -f "$run_dir/device.txt" ]]; then
  test "$(cut -d, -f1 "$run_dir/device.txt")" = "$(cut -d, -f1 "$run_dir/device-$SLURM_JOB_ID.txt")"
else
  cp "$run_dir/device-$SLURM_JOB_ID.txt" "$run_dir/device.txt"
fi
export AVNAV_RUNTIME_HOME="$run_dir/runtime-home"
export HF_MODULES_CACHE="$run_dir/hf-modules"
if [[ ! -f "$run_dir/completed.json" ]]; then
  bash study/runtime.sh study.train --cache "$cache" --out "$run_dir" \
    --variant "$variant" --seed "$seed" --steps "$steps" "$@"
fi
if [[ $variant == tel_* || $variant == mp3d_tel_* ]]; then
  # Single-sound telephone task: official test_telephone, upstream-style sampled actions.
  if [[ ! -f "$run_dir/test-sampled-telephone/metrics.json" ]]; then
    bash study/runtime.sh study.evaluate --cache "$cache" --out "$run_dir/test-sampled-telephone" \
      --variant "$variant" --checkpoint "$run_dir/best.pth" --split test_telephone --sample --seed 2027
  fi
  touch "$run_dir/.COMPLETE"
  exit 0
fi
if [[ $variant == mp3d_* ]]; then
  # Official MP3D test splits (heard = test_multiple, unheard = test_multiple_unheard),
  # upstream-style sampled actions; the T-selected evaluation runs separately (eval_split.sh).
  for split in heard unheard; do
    official=$([[ $split == heard ]] && echo test_multiple || echo test_multiple_unheard)
    if [[ ! -f "$run_dir/test-sampled-$split/metrics.json" ]]; then
      bash study/runtime.sh study.evaluate --cache "$cache" --out "$run_dir/test-sampled-$split" \
        --variant "$variant" --checkpoint "$run_dir/best.pth" --split "$official" --sample --seed 2027
    fi
  done
  touch "$run_dir/.COMPLETE"
  exit 0
fi
for split in heard unheard; do
  if [[ ! -f "$run_dir/test-$split/metrics.json" ]]; then
    bash study/runtime.sh study.evaluate --cache "$cache" --out "$run_dir/test-$split" \
      --variant "$variant" --checkpoint "$run_dir/best.pth" --split "test_paired_$split" \
      --split-path "splits/LATEST/test_paired_$split.json.gz"
  fi
done
# Sampled-action tests (upstream protocol); added after the formal 5M campaign,
# so runs launched from this commit on report both protocols.
for split in heard unheard; do
  if [[ ! -f "$run_dir/test-sampled-$split/metrics.json" ]]; then
    bash study/runtime.sh study.evaluate --cache "$cache" --out "$run_dir/test-sampled-$split" \
      --variant "$variant" --checkpoint "$run_dir/best.pth" --split "test_paired_$split" \
      --split-path "splits/LATEST/test_paired_$split.json.gz" --sample --seed 2027
  fi
done
touch "$run_dir/.COMPLETE"
