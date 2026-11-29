"""Evaluate a trained policy and record every step (action, grid position, distance).

Same episodes, sharding and metrics as study.evaluate, plus per-step traces so
failure modes (spinning, oscillating, walking into walls, wandering) can be
classified. Used to explain the greedy-vs-sampled gap; not part of training.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from habitat import VectorEnv
from habitat.datasets import make_dataset

from ss_baselines.common.environments import AudioNavRLEnv
from study.configuration import SCHEMES, replica_config
from study.evaluate import (build_policy, configure_runtime, episode_key, initial_state,
                            load_policy, write_json)
from study.features import FrozenFeatures


class TracedEnv(AudioNavRLEnv):
    def agent_cell(self):
        position = self.habitat_env.sim.get_agent_state().position
        return [round(float(position[0]) * 2) / 2, round(float(position[2]) * 2) / 2]


def make_worker(config, scenes, rank):
    seed = config.SEED + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    dataset = make_dataset(config.TASK_CONFIG.DATASET.TYPE, config=config.TASK_CONFIG.DATASET)
    dataset.episodes = [episode for episode in dataset.episodes if episode.scene_id in scenes]
    env = TracedEnv(config, dataset)
    env.seed(seed)
    return env


def traced_envs(config):
    dataset = make_dataset(config.TASK_CONFIG.DATASET.TYPE, config=config.TASK_CONFIG.DATASET)
    scenes = sorted({episode.scene_id for episode in dataset.episodes})
    count = min(config.NUM_PROCESSES, len(scenes))
    return VectorEnv(make_env_fn=make_worker,
                     env_fn_args=tuple((config, tuple(scenes[i::count]), i) for i in range(count)),
                     auto_reset_done=True)


@torch.no_grad()
def run(envs, policy, features, device, limit, sample):
    total = min(sum(envs.count_episodes()), limit or 10 ** 9)
    observations = envs.reset()
    current = envs.current_episodes()
    state, previous, masks = initial_state(policy, len(current), device)
    traces = [{"actions": [], "cells": [c], "dtg": []}
              for c in envs.call(["agent_cell"] * len(current))]
    result = {}
    while len(result) < total:
        _, actions, _, state = policy.act(features(observations), state, previous, masks,
                                          deterministic=not sample)
        picks = actions.flatten().tolist()
        observations, _, finished, infos = map(list, zip(*envs.step(picks)))
        cells = envs.call(["agent_cell"] * len(current))
        next_episodes = envs.current_episodes() if any(finished) else current
        keep = []
        for i, (episode, done, info) in enumerate(zip(current, finished, infos)):
            traces[i]["actions"].append(picks[i])
            traces[i]["dtg"].append(round(float(info["distance_to_goal"]), 3))
            if done:
                key = episode_key(episode)
                if key not in result and len(result) < total:
                    result[key] = {"scene": Path(episode.scene_id).parts[-3],
                                   "episode": str(episode.episode_id),
                                   "sound": episode.info["sound"],
                                   "success": float(info["success"]), "spl": float(info["spl"]),
                                   "steps": len(traces[i]["actions"]), **traces[i]}
                traces[i] = {"actions": [], "cells": [cells[i]], "dtg": []}
            else:
                traces[i]["cells"].append(cells[i])
            if episode_key(next_episodes[i]) not in result:
                keep.append(i)
        if len(result) == total:
            break
        for i in reversed(range(len(current))):
            if i not in keep:
                envs.pause_at(i)
        if not keep:
            raise RuntimeError(f"Only traced {len(result)} of {total} episodes")
        observations = [observations[i] for i in keep]
        current = [next_episodes[i] for i in keep]
        traces = [traces[i] for i in keep]
        state = state[:, keep]
        previous = actions[keep]
        masks = torch.tensor([[not finished[i]] for i in keep], dtype=torch.float32, device=device)
    rows = [result[key] for key in sorted(result)]
    return {"summary": {"episodes": len(rows), "sample": sample,
                        "success": sum(r["success"] for r in rows) / len(rows),
                        "spl": sum(r["spl"] for r in rows) / len(rows)},
            "episodes": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--variant", choices=SCHEMES, required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--split-path", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    configure_runtime(args.seed)
    vision, audio, _, _ = SCHEMES[args.variant]
    config = replica_config(args.out, args.cache, args.split, split_path=args.split_path,
                            seed=args.seed, workers=args.workers, waveform=audio)
    device = torch.device("cuda:0")
    envs = traced_envs(config)
    try:
        features = FrozenFeatures(device, vision, audio)
        policy = build_policy(envs, config, features, args.variant, device).eval()
        load_policy(policy, args.checkpoint)
        data = run(envs, policy, features, device, args.limit, args.sample)
        write_json(args.out / "traces.json", data)
        print(json.dumps(data["summary"]), flush=True)
    finally:
        envs.close()


if __name__ == "__main__":
    main()
