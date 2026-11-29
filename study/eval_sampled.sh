#!/usr/bin/env bash
# Re-evaluate a formal run's best.pth with stochastic action sampling, the
# protocol of the upstream ppo_trainer (deterministic=False) and of the
# official-checkpoint sanity check. Training is not repeated.
#
# Usage: eval_sampled.sh <variant>-<seed> <output-root> <code-snapshot>
#   <code-snapshot> is a read-only git-archive of the formal training commit
#   (ff29314) with a data symlink, verified against <code-snapshot>.sha256.
set -euo pipefail
run=$1
out_root=$2
code=$3
scratch=/gpfs/scratch/th3482/projects/soundspaces_avnav
src_run=$scratch/runs/replica-5m-v1/$run
out=$out_root/$run
variant=${run%-*}
mkdir -p "$out"
cd "$code"
sha256sum -c --quiet "$code.sha256"
sha256sum "$src_run/best.pth" > "$out/best.sha256"
export AVNAV_RUNTIME_HOME="$out/runtime-home" HF_MODULES_CACHE="$out/hf-modules"
for split in unheard heard; do
  [[ -f "$out/test-$split/metrics.json" ]] && continue
  bash study/runtime.sh study.evaluate --cache "$scratch/data/observations-habitat017-v1" \
    --out "$out/test-$split" --variant "$variant" --checkpoint "$src_run/best.pth" \
    --split "test_paired_$split" --split-path "splits/LATEST/test_paired_$split.json.gz" \
    --sample --seed 2027
done
touch "$out/.COMPLETE"
