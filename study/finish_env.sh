#!/usr/bin/env bash
set -euo pipefail
scratch=/gpfs/scratch/th3482/projects/soundspaces_avnav
prefix="$scratch/envs/habitat017-pytorch241-v1"
export PIP_CACHE_DIR="$scratch/cache/pip"
export XDG_CACHE_HOME="$scratch/cache/xdg"
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
test -f "$prefix/.READY"
"$prefix/bin/python" -m pip install 'moviepy==1.0.3' 'scikit-image==0.21.0' 'einops==0.8.1' 'timm==0.9.16'
"$prefix/bin/python" -m pip freeze --all > "$prefix/pip-freeze.txt"
"$prefix/bin/python" -c 'import habitat_sim, habitat, soundspaces; import study.configuration; print("SoundSpaces import passed")'
touch "$prefix/.STUDY_READY"
