#!/usr/bin/env bash
set -euo pipefail
scratch=/gpfs/scratch/th3482/projects/soundspaces_avnav
prefix="$scratch/envs/habitat017-pytorch241-v1"
export MAMBA_ROOT_PREFIX="$scratch/cache/mamba"
export CONDA_PKGS_DIRS="$scratch/cache/mamba/pkgs"
export PIP_CACHE_DIR="$scratch/cache/pip"
export XDG_CACHE_HOME="$scratch/cache/xdg"
export PYTHONNOUSERSITE=1
unset PYTHONPATH
mkdir -p "$scratch/envs/bootstrap" "$MAMBA_ROOT_PREFIX" "$PIP_CACHE_DIR" "$XDG_CACHE_HOME"
export TMPDIR="$scratch/cache/tmp-env-$SLURM_JOB_ID"
mkdir -p "$TMPDIR"
cd "$scratch/envs/bootstrap"
if [[ ! -x bin/micromamba ]]; then
  curl -fLSs --retry 4 -o micromamba.tar.bz2.part https://micro.mamba.pm/api/micromamba/linux-64/latest
  mv micromamba.tar.bz2.part micromamba.tar.bz2
  sha256sum micromamba.tar.bz2 > micromamba.sha256
  tar -xjf micromamba.tar.bz2 bin/micromamba
fi
mamba="$PWD/bin/micromamba"
"$mamba" --version
if [[ ! -x "$prefix/bin/python" ]]; then
  "$mamba" create -y -p "$prefix" --override-channels -c conda-forge -c aihabitat \
    'python=3.8' 'numpy=1.23.5' pip \
    'habitat-sim=0.1.7=py3.8_headless_linux_856d4b08c1a2632626bf0d205bf46471a99502b7'
fi
py="$prefix/bin/python"
"$py" -m pip install 'pip==25.0.1' 'setuptools==68.2.2' 'wheel==0.45.1' 'pytest-runner==6.0.1'
"$py" -m pip install --index-url https://download.pytorch.org/whl/cu124 \
  'torch==2.4.1+cu124' 'torchvision==0.19.1+cu124' 'torchaudio==2.4.1+cu124'
"$py" -m pip install \
  'numpy==1.23.5' 'scipy==1.10.1' 'numba==0.58.1' 'numpy-quaternion==2023.0.4' \
  'gym==0.23.1' 'yacs==0.1.8' 'attrs==23.2.0' 'opencv-python-headless==4.8.1.78' \
  'imageio==2.34.2' 'imageio-ffmpeg==0.5.1' 'librosa==0.9.2' 'networkx==2.8.8' \
  'tqdm==4.67.1' 'tensorboard==2.14.0' 'gym-notices==0.0.8' 'soundfile==0.12.1' \
  'transformers==4.46.3' 'torchinfo==1.8.0' 'matplotlib==3.7.5' 'filelock==3.16.1'
if [[ ! -s habitat-lab-v0.1.7.tar.gz ]]; then
  curl -fLSs --retry 4 -o habitat-lab-v0.1.7.tar.gz.part https://codeload.github.com/facebookresearch/habitat-lab/tar.gz/refs/tags/v0.1.7
  mv habitat-lab-v0.1.7.tar.gz.part habitat-lab-v0.1.7.tar.gz
fi
sha256sum habitat-lab-v0.1.7.tar.gz > habitat-lab-v0.1.7.sha256
"$py" -m pip install --no-deps --no-build-isolation "$PWD/habitat-lab-v0.1.7.tar.gz"
"$py" -c 'import habitat_sim, habitat, torch, torchvision, torchaudio; print(habitat.__version__, torch.__version__, torch.version.cuda)'
"$mamba" list -p "$prefix" --explicit > "$prefix/conda-explicit.txt"
"$py" -m pip freeze --all > "$prefix/pip-freeze.txt"
touch "$prefix/.READY"
