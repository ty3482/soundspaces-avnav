#!/usr/bin/env bash
set -euo pipefail
scratch=/gpfs/scratch/th3482/projects/soundspaces_avnav
version=replica-v1
assets="$scratch/downloads/$version"
data="$scratch/data/$version"
base=https://dl.fbaipublicfiles.com/SoundSpaces
mkdir -p "$assets" "$data"
cd "$assets"

fetch() {
  local url=$1 dest=$2
  if [[ ! -s "$dest" ]]; then
    curl -fLSs --retry 5 --retry-delay 2 --connect-timeout 25 -C - -o "$dest.part" "$url"
    mv "$dest.part" "$dest"
  fi
}

stage_archive() {
  local url=$1 file=$2 expected=$3 local_stage
  if [[ ! -d "$data/$expected" ]]; then
    fetch "$url" "$file"
    local_stage=$(mktemp -d "$data/.extract-${file%%.*}.XXXXXX")
    tar -xf "$file" -C "$local_stage"
    test -d "$local_stage/$expected"
    mv "$local_stage/$expected" "$data/$expected"
    rmdir "$local_stage"
  fi
}

stage_archive "$base/metadata.tar.xz" metadata.tar.xz metadata &
metadata_pid=$!
stage_archive "$base/datasets.tar.xz" datasets.tar.xz datasets &
episodes_pid=$!
stage_archive "$base/sounds.tar.xz" sounds.tar.xz sounds &
sounds_pid=$!
stage_archive "$base/pretrained_weights.tar.xz" pretrained_weights.tar.xz pretrained_weights &
weights_pid=$!

stage_replica() {
  local replica_stage="$data/scene_datasets/.replica-staging"
  if [[ -d "$data/scene_datasets/replica" ]]; then
    return
  fi
  local mirror=https://github.com/facebookresearch/Replica-Dataset/releases/download/v1.0
  export mirror
  printf '%s\n' {a..q} | xargs -P 5 -I '{}' bash -c '
    set -euo pipefail
    part="replica_v1_0.tar.gz.parta$1"
    fetch "$mirror/$part" "$part"
  ' _ '{}'
  mkdir -p "$replica_stage"
  cat replica_v1_0.tar.gz.parta{a..q} | tar --use-compress-program='pigz -p 6' -xf - -C "$replica_stage"
  fetch https://dl.fbaipublicfiles.com/habitat/Replica/additional_habitat_configs.zip additional_habitat_configs.zip
  unzip -qn additional_habitat_configs.zip -d "$replica_stage"
  test -f "$replica_stage/office_1/habitat/mesh_semantic.ply"
  mv "$replica_stage" "$data/scene_datasets/replica"
  echo 'Replica mesh and Habitat configs ready'
}

stage_rir() {
  local scene=$1 archive_stage
  if [[ ! -d "$data/binaural_rirs/replica/$scene" ]]; then
    fetch "$base/binaural_rirs/replica/$scene.tar.gz" "rir-$scene.tar.gz"
    archive_stage=$(mktemp -d "$data/.extract-rir-$scene.XXXXXX")
    tar -xf "rir-$scene.tar.gz" -C "$archive_stage"
    mv "$archive_stage/data/binaural_rirs/replica/$scene" "$data/binaural_rirs/replica/$scene"
    rmdir "$archive_stage/data/binaural_rirs/replica" "$archive_stage/data/binaural_rirs" "$archive_stage/data" "$archive_stage"
    echo "RIR ready $scene"
  fi
}

export -f fetch stage_rir
export base data
stage_replica &
replica_pid=$!
wait "$metadata_pid"
mkdir -p "$data/binaural_rirs/replica"
find "$data/metadata/replica" -mindepth 1 -maxdepth 1 -type d -printf '%f\0' | sort -z \
  | xargs -0 -P 5 -I '{}' bash -c 'set -euo pipefail; stage_rir "$1"' _ '{}'
for pid in "$episodes_pid" "$sounds_pid" "$weights_pid" "$replica_pid"; do
  wait "$pid"
done
for metadata in "$data"/metadata/replica/*/; do
  scene=$(basename "$metadata")
  test -s "$data/scene_datasets/replica/$scene/habitat/mesh_semantic.ply"
  test -d "$data/binaural_rirs/replica/$scene"
done
sha256sum ./*.tar.* ./additional_habitat_configs.zip > "$data/.downloads.sha256"
mv "$data/.downloads.sha256" "$data/downloads.sha256"
touch "$data/.READY"
echo "Replica inputs ready at $data"
