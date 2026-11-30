#!/usr/bin/env bash
# Versioned Python 3.8 copy of a pinned remote-code model: every .py gets
# "from __future__ import annotations" (PEP 585 hints), weights are symlinked unchanged.
# Usage: adapt_py38.sh <pinned-source-dir>   ->   <pinned-source-dir>-py38-v1
set -euo pipefail
source_dir=${1%/}; destination="$source_dir-py38-v1"
[[ -f "$destination/.READY" ]] && exit 0
(cd "$source_dir"; sha256sum -c --quiet SHA256SUMS)
staging=$(mktemp -d "$(dirname "$source_dir")/.py38.XXXXXX")
for file in "$source_dir"/*.py; do
  { printf 'from __future__ import annotations\n'; cat "$file"; } > "$staging/${file##*/}"
done
ln -s "$source_dir/model.safetensors" "$staging/model.safetensors"
cp "$source_dir"/{config.json,preprocessor_config.json,SOURCE} "$staging/"
(cd "$staging"; sha256sum -- *.py *.json model.safetensors > SHA256SUMS)
touch "$staging/.READY"; find "$staging" -maxdepth 1 -type f -exec chmod a-w {} +; chmod a-w "$staging"
mv "$staging" "$destination"
