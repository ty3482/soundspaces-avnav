#!/usr/bin/env bash
set -euo pipefail
scratch=/gpfs/scratch/th3482/projects/soundspaces_avnav
root="$scratch/data/encoder_weights"
mkdir -p "$root"

stage_model() {
  local model=$1 revision=$2 slug=$3
  shift 3
  local destination="$root/$slug-$revision"
  local staging="$root/.$slug-$revision.part"
  if [[ -f "$destination/.READY" ]]; then
    return
  fi
  mkdir -p "$staging"
  for file in "$@"; do
    if [[ ! -s "$staging/$file" ]]; then
      curl -fLSs --retry 5 --connect-timeout 25 \
        -o "$staging/$file.part" "https://huggingface.co/$model/resolve/$revision/$file"
      mv "$staging/$file.part" "$staging/$file"
    fi
  done
  (cd "$staging"; sha256sum "$@" > SHA256SUMS)
  printf '%s\n%s\n' "$model" "$revision" > "$staging/SOURCE"
  touch "$staging/.READY"
  chmod a-w "$staging"/*
  chmod a-w "$staging"
  mv "$staging" "$destination"
  echo "Frozen model ready at $destination"
}

stage_model facebook/dinov2-small ed25f3a31f01632728cabb09d1542f84ab7b0056 dinov2-small \
  config.json preprocessor_config.json model.safetensors &
vision_pid=$!
stage_model labhamlet/wavjepa-nat-base 15d95ff67fa98117b17e83a1653bbca97877ff6f wavjepa-nat-base \
  config.json preprocessor_config.json model.safetensors audio_extractor.py configuration_wavjepa_nat.py \
  feature_extraction_wavjepa_nat.py model.py modeling_wavjepa_nat.py pos_embed.py types.py utils.py &
audio_pid=$!
wait "$vision_pid"
wait "$audio_pid"
