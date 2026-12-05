"""Check the MP3D environment end to end on real episodes (data -> data/mp3d-v1).

(1) The audio goal is 1 s of 16 kHz stereo and is never silent while the source plays (a
    silent step would mean a zero-filled RIR); RIRs come from the per-scene tars.
(2) Depth and RGB come from the MP3D observation cache with the Replica cache format.
(3) The forward step and the spatial-map cell are the 1 m MP3D grid: after a successful
    MOVE_FORWARD the previous node sits one cell behind the agent.
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from ss_baselines.common.env_utils import make_env_fn
from study.configuration import replica_config
from study.spatial_map import KEY, SIZE
from study.worker import StudyEnv

C = SIZE // 2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scenes", nargs="+", required=True)
    p.add_argument("--episodes", type=int, default=6)
    args = p.parse_args()
    # the official val split is one file (no per-scene content): write the chosen scenes' episodes
    source = Path("data/datasets/audionav/mp3d/v1/val_multiple_unheard/val_multiple_unheard.json.gz")
    with gzip.open(source, "rt") as stream:
        data = json.load(stream)
    data["episodes"] = [e for e in data["episodes"] if e["scene_id"].split("/")[0] in args.scenes]
    args.out.mkdir(parents=True, exist_ok=True)
    subset = args.out / "val_subset.json.gz"
    with gzip.open(subset, "wt") as stream:
        json.dump(data, stream)
    config = replica_config(args.out, args.cache, "val_multiple_unheard", split_path=subset, seed=101,
                            workers=1, waveform=True, spatial_map=True, dataset="mp3d")
    sim_cfg = config.TASK_CONFIG.SIMULATOR
    assert sim_cfg.GRID_SIZE == 1.0 and sim_cfg.FORWARD_STEP_SIZE == 1.0 and sim_cfg.AUDIO.RIR_SAMPLING_RATE == 16000
    assert data["episodes"], "no episodes in the given scenes"
    env = make_env_fn(config, StudyEnv, 0)
    episodes = data["episodes"]
    steps = moved = 0
    rms = []
    try:
        for _ in range(min(args.episodes, len(episodes))):
            obs = env.reset()
            for step in range(30):
                audio = obs["audiogoal"]
                assert audio.shape == (2, 16000), audio.shape
                energy = float(np.sqrt(np.mean(np.square(audio))))
                rms.append(energy)
                assert energy > 0, f"silent audio at step {step} (zero-filled RIR?)"
                assert obs["depth"].shape == (128, 128, 1) and obs["depth"].max() > 0
                before = env._pose()[0]
                obs, _, done, _ = env.step(action=1 if step % 4 else 3)
                steps += 1
                if done:
                    break
                if step % 4 and env._pose()[0] != before:
                    assert obs[KEY][0, C + 1, C] > 0, "previous node not one cell behind (grid mismatch)"
                    moved += 1
    finally:
        env.close()
    assert moved > 0, "the agent never moved"
    print(f"mp3d env OK: {steps} steps, {moved} forward moves checked, audio RMS median {np.median(rms):.4g} "
          f"min {min(rms):.4g}")


if __name__ == "__main__":
    main()
