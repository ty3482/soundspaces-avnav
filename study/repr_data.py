"""Offline data for learning sound-invariant spatial audio representations.

Training data (train scenes, training-sound pool only): every sampled episode is walked
twice along the same trajectory (70% closed-loop expert, 30% random, seeded by episode),
once with each of two different training sounds, so step t of both walks is a positive
pair: same receiver pose and source position, different sound. Evaluation data: the
paired test geometry with heard and with unheard sounds (identical walks), never used for
training. Each step stores the generic time-frequency input (probe_audio.tf_features), the
binaural waveform resampled to 16 kHz (float16), and geometry labels (bearing quadrant,
geodesic distance in nodes).
"""

import argparse
import copy
import json
import zlib
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from study.configuration import replica_config
from study.probe_audio import expert_step, ground_truth, tf_features
from study.worker import episode_id, make_evaluation_worker


def walk(env, episode_count, steps, out, tag):
    rows = {"tf": [], "wave16k": [], "quadrant": [], "nodes": [], "episode": [], "step": [], "sound": []}
    for i in range(episode_count):
        obs = env.reset()
        episode = env.habitat_env.current_episode
        key = episode_id(episode)
        rng = np.random.default_rng(zlib.crc32(repr(key).encode()))
        sim = env.habitat_env.sim
        for step in range(steps):
            wave = np.asarray(obs["audiogoal"], dtype=np.float64)
            rows["tf"].append(tf_features(wave))
            rows["wave16k"].append(resample_poly(wave, 160, 441, axis=-1).astype(np.float16))
            quadrant, nodes = ground_truth(sim)
            rows["quadrant"].append(quadrant)
            rows["nodes"].append(nodes)
            rows["episode"].append(i)
            rows["step"].append(step)
            rows["sound"].append(episode.info["sound"])
            expert = expert_step(sim)
            action = (int(rng.choice([1, 2, 3], p=[0.6, 0.2, 0.2]))
                      if expert is None or rng.random() < 0.3 else expert)
            obs, _, done, _ = env.step(action=action)
            if done:
                break
    data = {k: np.asarray(v) for k, v in rows.items()}
    np.savez(out / f"{tag}.npz", **data)
    return len(data["nodes"])


def make_env(args, split, split_path, keys, sound_of, label):
    config = replica_config(args.out / f"env-{label}", args.cache, split, split_path=split_path,
                            seed=2027, workers=1, waveform=True)
    env = make_evaluation_worker(config, ("episode", [k for k, _ in keys]), 0)
    # Replace the dataset with the requested (episode, sound) copies in order.
    by_key = {episode_id(e): e for e in env.habitat_env.episodes}
    episodes = []
    for key, sound in keys:
        e = copy.deepcopy(by_key[key])
        if sound is not None:
            e.info = {**e.info, "sound": sound}
        episodes.append(e)
    env.habitat_env.episodes = episodes
    env.habitat_env.episode_iterator = iter(episodes)
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True, help="directory with test_paired_*.json.gz")
    parser.add_argument("--train-episodes", type=int, default=600)
    parser.add_argument("--test-episodes", type=int, default=300)
    parser.add_argument("--steps", type=int, default=30)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    from habitat.datasets import make_dataset

    # Training pairs: train_multiple geometry, two training sounds per episode.
    config = replica_config(args.out / "env-probe", args.cache, "train_multiple", seed=2027, workers=1,
                            waveform=True)
    dataset = make_dataset(config.TASK_CONFIG.DATASET.TYPE, config=config.TASK_CONFIG.DATASET)
    pool = sorted({e.info["sound"] for e in dataset.episodes})
    every = sorted(episode_id(e) for e in dataset.episodes)
    chosen = every[:: max(1, len(every) // args.train_episodes)][: args.train_episodes]
    rng = np.random.default_rng(416)
    pairs = [tuple(rng.choice(pool, size=2, replace=False)) for _ in chosen]
    meta = {"pool": pool, "train_episodes": len(chosen), "steps": args.steps}
    for view in (0, 1):
        keys = [(k, str(p[view])) for k, p in zip(chosen, pairs)]
        env = make_env(args, "train_multiple", None, keys, None, f"train{view}")
        meta[f"train{view}_samples"] = walk(env, len(keys), args.steps, args.out, f"train-view{view}")
        env.close()
    # Held-out evaluation: paired test geometry with heard / unheard sounds as published.
    for label in ("heard", "unheard"):
        split_file = args.splits / f"test_paired_{label}.json.gz"
        config = replica_config(args.out / f"env-{label}", args.cache, label, split_path=split_file,
                                seed=2027, workers=1, waveform=True)
        dataset = make_dataset(config.TASK_CONFIG.DATASET.TYPE, config=config.TASK_CONFIG.DATASET)
        every = sorted(episode_id(e) for e in dataset.episodes)
        keys = [(k, None) for k in every[:: max(1, len(every) // args.test_episodes)][: args.test_episodes]]
        env = make_env(args, label, split_file, keys, None, label)
        meta[f"test_{label}_samples"] = walk(env, len(keys), args.steps, args.out, f"test-{label}")
        env.close()
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: v for k, v in meta.items() if k != "pool"}))


if __name__ == "__main__":
    main()
