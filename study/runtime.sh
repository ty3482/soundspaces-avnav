#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
scratch=/gpfs/scratch/th3482/projects/soundspaces_avnav
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONHASHSEED=0
export PYTHONWARNINGS=ignore::DeprecationWarning
unset PYTHONPATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HOME="$scratch/cache/huggingface"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCH_HOME="$scratch/cache/torch"
export XDG_CACHE_HOME="$scratch/cache/xdg"
export NUMBA_CACHE_DIR="$scratch/cache/numba"
export MPLCONFIGDIR="$scratch/cache/matplotlib"
case "${AVNAV_RUNTIME_HOME:-}" in
  '') ;;
  *) mkdir -p "$AVNAV_RUNTIME_HOME"; export HOME="$AVNAV_RUNTIME_HOME" ;;
esac
prefix="$scratch/envs/habitat017-pytorch241-v1"
test -f "$prefix/.STUDY_READY"
if [[ "${AVNAV_SYSTEM_EGL:-0}" == 1 ]]; then
  # Keep EGL, OpenGL, and their GLVND dispatch from a single system provider.
  export LD_PRELOAD=/lib64/libGLdispatch.so.0:/lib64/libEGL.so.1:/lib64/libOpenGL.so.0
  export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
fi
exec "$prefix/bin/python" -m "$@"
