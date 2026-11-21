#!/usr/bin/env bash
set -euo pipefail
root=/gpfs/scratch/th3482/projects/soundspaces_avnav/data/encoder_weights
revision=15d95ff67fa98117b17e83a1653bbca97877ff6f
source_dir="$root/wavjepa-nat-base-$revision"
destination="$source_dir-py38-v1"
if [[ -f "$destination/.READY" ]]; then
  exit 0
fi
(cd "$source_dir"; sha256sum -c SHA256SUMS)
staging=$(mktemp -d "$root/.wavjepa-py38-v1.XXXXXX")
for file in "$source_dir"/*.py; do
  # The author's modules use PEP 585 annotations. Defer their evaluation for
  # Python 3.8, which is the newest Python offered by Habitat-Sim 0.1.7.
  { printf 'from __future__ import annotations\n'; cat "$file"; } > "$staging/${file##*/}"
done
ln -s "$source_dir/model.safetensors" "$staging/model.safetensors"
cp "$source_dir"/{config.json,preprocessor_config.json,SOURCE} "$staging/"
(cd "$staging"; sha256sum -- *.py *.json model.safetensors > SHA256SUMS)
touch "$staging/.READY"
find "$staging" -maxdepth 1 -type f -exec chmod a-w {} +
chmod a-w "$staging"
mv "$staging" "$destination"
