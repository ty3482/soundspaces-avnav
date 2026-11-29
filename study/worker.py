"""Serializable training state for Replica's deterministic discrete simulator."""

import copy
import hashlib
import pickle
import random

import numpy as np
import torch
from habitat.datasets import make_dataset

from ss_baselines.common.environments import AudioNavRLEnv


def episode_id(episode):
    return episode.scene_id, str(episode.episode_id)


def make_evaluation_worker(config, scenes, rank):
    seed = config.SEED + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    dataset = make_dataset(config.TASK_CONFIG.DATASET.TYPE, config=config.TASK_CONFIG.DATASET)
    if isinstance(scenes, tuple) and len(scenes) == 2 and scenes[0] in ("scene", "episode"):
        kind, members = scenes
    else:  # formal-run call signature: a tuple of scene ids
        kind, members = "scene", scenes
    members = set(members)
    if kind == "scene":
        dataset.episodes = [episode for episode in dataset.episodes if episode.scene_id in members]
    else:
        dataset.episodes = [episode for episode in dataset.episodes if episode_id(episode) in members]
    env = AudioNavRLEnv(config, dataset)
    env.seed(seed)
    return env


class StudyEnv(AudioNavRLEnv):
    def __init__(self, config, dataset=None):
        super().__init__(config, dataset)
        self.history = []
        self.by_index = tuple(sorted(self.habitat_env.episodes, key=episode_id))
        self.by_id = {episode_id(ep): i for i, ep in enumerate(self.by_index)}
        if len(self.by_id) != len(self.by_index):
            raise ValueError("Replica episode IDs must be unique within each scene")

    def reset(self):
        self.history = []
        return super().reset()

    def step(self, *args, **kwargs):
        action = kwargs["action"]
        self.history.append(int(action["action"] if isinstance(action, dict) else action))
        return super().step(*args, **kwargs)

    def expert_action(self):
        action = self.habitat_env.sim.get_oracle_action()
        if action is None:
            raise RuntimeError("No oracle action for this training transition")
        return int(action)

    def trace(self):
        rng = (random.getstate(), np.random.get_state(), torch.get_rng_state().numpy())
        return (episode_id(self.habitat_env.current_episode), tuple(self.history),
                hashlib.sha256(pickle.dumps(rng, protocol=4)).hexdigest())

    def checkpoint(self):
        env = self.habitat_env
        cursor = env.episode_iterator
        iterator_state = {key: value for key, value in vars(cursor).items()
                          if key not in ("episodes", "_iterator")}
        indices = np.fromiter(
            (self.by_id[episode_id(ep)] for ep in copy.copy(cursor._iterator)), dtype=np.uint32
        )
        return {
            "current": self.by_id[episode_id(env.current_episode)],
            "actions": tuple(self.history),
            "iterator_state": iterator_state,
            "remaining": indices,
            "cycle": np.fromiter(
                (self.by_id[episode_id(ep)] for ep in cursor.episodes), dtype=np.uint32
            ),
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state().numpy().copy(),
        }

    def restore(self, snapshot):
        env = self.habitat_env
        cursor = env.episode_iterator
        # Replaying one in-progress episode also reconstructs task measures,
        # simulator orientation, current reward distance, and oracle cursor.
        env.episode_iterator = iter((self.by_index[snapshot["current"]],))
        observations = self.reset()
        for action in snapshot["actions"]:
            observations, _, done, _ = self.step(action=action)
            if done:
                raise RuntimeError("Resume replay reached a terminal step")
        for key, value in snapshot["iterator_state"].items():
            setattr(cursor, key, value)
        cursor.episodes = [self.by_index[i] for i in snapshot["cycle"]]
        cursor._iterator = iter([self.by_index[i] for i in snapshot["remaining"]])
        env.episode_iterator = cursor
        random.setstate(snapshot["python_rng"])
        np.random.set_state(snapshot["numpy_rng"])
        torch.set_rng_state(torch.from_numpy(snapshot["torch_rng"]))
        return observations
