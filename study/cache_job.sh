#!/usr/bin/env bash
set -euo pipefail
scratch=/gpfs/scratch/th3482/projects/soundspaces_avnav
cache="$scratch/data/observations-habitat017-v1"
export AVNAV_RUNTIME_HOME="$scratch/cache/render-home"
export AVNAV_SYSTEM_EGL=1
export MAGNUM_LOG=quiet
export GLOG_minloglevel=2
hostname
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
for metadata in data/metadata/replica/*/; do
  scene=$(basename "$metadata")
  if [[ ! -s "$cache/replica/$scene.pkl" ]]; then
    # The old Magnum build does not reliably construct a second context
    # after destroying a Simulator in the same process.
    bash study/runtime.sh study.cache_observations --cache "$cache" --scenes "$scene"
  fi
done
cd "$cache"
test "$(find replica -maxdepth 1 -type f -name '*.pkl' | wc -l)" -eq 18
sha256sum replica/*.pkl > .observations.sha256.part
mv .observations.sha256.part observations.sha256
sha256sum /lib64/libGLdispatch.so.0 /lib64/libEGL.so.1 /lib64/libOpenGL.so.0 \
  /lib64/libEGL_nvidia.so.0 /usr/share/glvnd/egl_vendor.d/10_nvidia.json > egl-runtime.sha256
chmod a-w replica/*.pkl observations.sha256 egl-runtime.sha256
touch .READY
