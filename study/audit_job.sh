#!/usr/bin/env bash
set -euo pipefail

runs=$1
output=$2
project=$3
scratch=/gpfs/scratch/th3482/projects/soundspaces_avnav
prefix="$scratch/envs/habitat017-pytorch241-v1"
cd "$project"
mkdir "$output"
export AVNAV_RUNTIME_HOME="$output/runtime-home"

for run in "$runs"/*-[0-9][0-9][0-9]; do
  test -f "$run/.COMPLETE"
  mapfile -t revision < "$run/git-revision.txt"
  test "$(git rev-parse "${revision[0]}^{tree}")" = "${revision[1]}"
  (
    cd "$run/source"
    sha256sum -c --quiet "$run/source.sha256"
    sha256sum -c --quiet "$run/assets.sha256"
  )
done
printf '%s\n' "Verified all formal source snapshots and input manifest identifiers."
(
  cd "$prefix"
  test -f .FROZEN
  test -z "$(find . -type f -perm /222 -print -quit)"
  sha256sum -c --quiet environment.sha256
  sha256sum environment.sha256
) > "$output/environment-verification.txt"
printf '%s\n' "Reverified the full frozen environment."
bash study/runtime.sh study.audit_weights --runs "$runs" --out "$output/checkpoints.json"
touch "$output/.COMPLETE"
