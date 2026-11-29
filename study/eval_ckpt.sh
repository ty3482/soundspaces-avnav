#!/usr/bin/env bash
# Sampled-action evaluation of a retained checkpoint (best or last) of a formal run
# on validation and/or the paired tests, for re-selecting checkpoints by the
# sampled protocol. Usage: eval_ckpt.sh <variant>-<seed> <best|last> <out-root> <code-snapshot> <split>...
#   split: val | heard | unheard
set -euo pipefail
run=$1; ckpt=$2; out_root=$3; code=$4; shift 4
scratch=/gpfs/scratch/th3482/projects/soundspaces_avnav
src_run=$scratch/runs/replica-5m-v1/$run
variant=${run%-*}
cd "$code"
sha256sum -c --quiet "$code.sha256"
out=$out_root/$run/$ckpt
mkdir -p "$out"
sha256sum "$src_run/$ckpt.pth" > "$out/checkpoint.sha256"
export AVNAV_RUNTIME_HOME="$out/runtime-home" HF_MODULES_CACHE="$out/hf-modules"
for split in "$@"; do
  [[ -f "$out/sampled-$split/metrics.json" ]] && continue
  if [[ $split == val ]]; then
    args=(--split val_multiple_unheard --workers 4)
  else
    args=(--split "test_paired_$split" --split-path "splits/LATEST/test_paired_$split.json.gz")
  fi
  bash study/runtime.sh study.evaluate --cache "$scratch/data/observations-habitat017-v1" \
    --out "$out/sampled-$split" --variant "$variant" --checkpoint "$src_run/$ckpt.pth" \
    --sample --seed 2027 "${args[@]}"
done
touch "$out/.COMPLETE-$(IFS=-; echo "$*")"
