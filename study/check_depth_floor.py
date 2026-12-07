"""Measure how far below the camera the floor appears in the depth observations the agent
actually receives (study.worker.StudyEnv), with the same back-projection as
study.spatial_map._project_depth. The depth map channels assume the floor 1.10 m below the
camera (measured on Replica); this checks that assumption on another dataset (e.g. MP3D)
before the depth-map variants are trained there.

For each observation the bottom-centre pixels (rows 85-100%, columns 40-60%) are
back-projected; their median drop below the camera is one sample. Prints the distribution.
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from ss_baselines.common.env_utils import make_env_fn
from study.configuration import replica_config
from study.spatial_map import HFOV, MAX_DEPTH
from study.worker import StudyEnv


def floor_drop(depth):
    d = np.asarray(depth, dtype=np.float64)[..., 0] * MAX_DEPTH
    h, w = d.shape
    focal = (w / 2) / np.tan(np.deg2rad(HFOV / 2))
    v = np.arange(h)[:, None] + 0.5
    drop = (v - h / 2) / focal * d  # metres below the camera, along the vertical
    rows, cols = slice(int(h * 0.85), h), slice(int(w * 0.4), int(w * 0.6))
    ok = (d[rows, cols] > 0.05) & (d[rows, cols] < MAX_DEPTH * 0.99)
    return float(np.median(drop[rows, cols][ok])) if ok.sum() > 50 else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dataset", choices=("replica", "mp3d"), required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--scenes", nargs="+", required=True)
    p.add_argument("--episodes", type=int, default=8)
    args = p.parse_args()
    source = Path(f"data/datasets/audionav/{args.dataset}/v1/{args.split}/{args.split}.json.gz")
    with gzip.open(source, "rt") as stream:
        data = json.load(stream)
    data["episodes"] = [e for e in data["episodes"] if any(s in e["scene_id"] for s in args.scenes)]
    assert data["episodes"], "no episodes in the given scenes"
    args.out.mkdir(parents=True, exist_ok=True)
    subset = args.out / "subset.json.gz"
    with gzip.open(subset, "wt") as stream:
        json.dump(data, stream)
    config = replica_config(args.out, args.cache, args.split, split_path=subset, seed=101, workers=1,
                            waveform=True, spatial_map="depth", dataset=args.dataset)
    env = make_env_fn(config, StudyEnv, 0)
    drops = []
    try:
        for _ in range(min(args.episodes, len(data["episodes"]))):
            obs = env.reset()
            for step in range(40):
                value = floor_drop(obs["depth"])
                if value is not None:
                    drops.append(value)
                obs, _, done, _ = env.step(action=1 if step % 3 else 3)
                if done:
                    break
    finally:
        env.close()
    q = np.percentile(drops, [10, 25, 50, 75, 90])
    print(f"{args.dataset} floor below camera over {len(drops)} views: p10 {q[0]:.3f} p25 {q[1]:.3f} "
          f"median {q[2]:.3f} p75 {q[3]:.3f} p90 {q[4]:.3f} (assumed 1.10)")


if __name__ == "__main__":
    main()
