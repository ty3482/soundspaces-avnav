#!/usr/bin/env bash
set -euo pipefail
prefix=/gpfs/scratch/th3482/projects/soundspaces_avnav/envs/habitat017-pytorch241-v1
test -f "$prefix/.STUDY_READY"
if [[ -f "$prefix/.FROZEN" ]]; then
  exit 0
fi
cd "$prefix"
# Break Conda hard links before removing write permissions from this prefix.
while IFS= read -r -d '' file; do
  temporary="$file.freeze-$SLURM_JOB_ID"
  cp --reflink=auto --preserve=all "$file" "$temporary"
  mv "$temporary" "$file"
done < <(find . -type f -links +1 -print0)
find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > ../environment.sha256.part
mv ../environment.sha256.part environment.sha256
touch .FROZEN
find . -type f -exec chmod a-w {} +
find . -type d -exec chmod a-w {} +
sha256sum -c --quiet environment.sha256
