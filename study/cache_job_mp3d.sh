#!/usr/bin/env bash
# Render the MP3D observation cache (RGB + depth at every graph node and heading) while the
# meshes are still arriving: a scene is rendered once its .glb is complete (the glTF header's
# total length equals the file size) and its .navmesh exists with a stable size. Loops until
# every scene listed in $SCENES has a cache file, then writes checksums and .READY.
# Usage (from a source snapshot whose data -> data/mp3d-v1):
#   MESH_ROOT=<dir with <scene>/<scene>.glb> SCENES=<file> bash study/cache_job_mp3d.sh
set -euo pipefail
scratch=/gpfs/scratch/th3482/projects/soundspaces_avnav
cache="$scratch/data/observations-habitat017-mp3d-v1"
export AVNAV_RUNTIME_HOME="$scratch/cache/render-home"
export AVNAV_SYSTEM_EGL=1 MAGNUM_LOG=quiet GLOG_minloglevel=2
python=$scratch/envs/habitat017-pytorch241-v1/bin/python
hostname
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
mkdir -p "$cache/mp3d"
complete() {  # $1 = scene
  local glb="$MESH_ROOT/$1/$1.glb" nav="$MESH_ROOT/$1/$1.navmesh"
  [[ -s $glb && -s $nav ]] || return 1
  local s1 s2; s1=$(stat -c %s "$nav"); sleep 2; s2=$(stat -c %s "$nav")
  [[ $s1 == "$s2" ]] || return 1
  "$python" -I -c "import struct,os,sys; f=open(sys.argv[1],'rb'); h=f.read(12); sys.exit(0 if h[:4]==b'glTF' and struct.unpack('<I',h[8:12])[0]==os.path.getsize(sys.argv[1]) else 1)" "$glb"
}
while true; do
  left=0
  for scene in $(cat "$SCENES"); do
    [[ -s "$cache/mp3d/$scene.pkl" ]] && continue
    if complete "$scene"; then
      # one scene per process: the old Magnum build cannot reliably open a second context
      bash study/runtime.sh study.cache_observations --cache "$cache" --dataset mp3d --scenes "$scene"
    else
      left=$((left + 1))
    fi
  done
  echo "$(date +%T) scenes waiting for meshes: $left"
  [[ $left == 0 ]] && break
  sleep 300
done
cd "$cache"
test "$(find mp3d -maxdepth 1 -type f -name '*.pkl' | wc -l)" -eq "$(wc -w < "$SCENES")"
sha256sum mp3d/*.pkl > .observations.sha256.part
mv .observations.sha256.part observations.sha256
sha256sum /lib64/libGLdispatch.so.0 /lib64/libEGL.so.1 /lib64/libOpenGL.so.0 \
  /lib64/libEGL_nvidia.so.0 /usr/share/glvnd/egl_vendor.d/10_nvidia.json > egl-runtime.sha256
chmod a-w mp3d/*.pkl observations.sha256 egl-runtime.sha256
touch .READY
