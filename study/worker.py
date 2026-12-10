"""Serializable training state for Replica's deterministic discrete simulator."""

import copy
import hashlib
import itertools
import pickle
import random
from collections import Counter

import numpy as np
import torch
from habitat.core.dataset import EpisodeIterator
from habitat.datasets import make_dataset

from ss_baselines.common.environments import AudioNavRLEnv
from study.spatial_map import SpatialMapMixin
from study.waypoints import WaypointMixin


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
    env = (MapEvalEnv if config.get("STUDY_SPATIAL_MAP", False) else EvalEnv)(config, dataset)
    env.seed(seed)
    return env


def _action_id(kwargs):
    action = kwargs["action"]
    return int(action["action"] if isinstance(action, dict) else action)


class EvalEnv(AudioNavRLEnv):
    """Evaluation environment; agent_cell() is a read-only query used by --trace."""

    def agent_cell(self):
        position = self.habitat_env.sim.get_agent_state().position
        return [round(float(position[0]), 2), round(float(position[2]), 2)]


class MapEvalEnv(WaypointMixin, SpatialMapMixin, EvalEnv):
    """Evaluation environment with the egocentric spatial memory (study.spatial_map) and,
    with STUDY_WAYPOINTS, waypoint actions (study.waypoints)."""

    def __init__(self, config, dataset=None):
        super().__init__(config, dataset)
        self._map_init(config)
        self._waypoint_init(config)
        # study.localise evaluation options (eval only)
        self._planner_graph = bool(config.get("STUDY_PLANNER_GRAPH", False))
        self._obstacle_cost = float(config.get("STUDY_PLANNER_OBSTACLE_COST", 8.0))
        self._scan_radius = int(config.get("STUDY_PLANNER_SCAN_RADIUS", 0))
        self._unknown_cost = float(config.get("STUDY_PLANNER_UNKNOWN_COST", 1.5))

    def reset(self):
        return self._waypoint_observe(self._map_reset(super().reset()))

    def step(self, *args, **kwargs):
        if self.waypoints_on:
            return self._waypoint_step(kwargs["action"])
        return self._low_step(*args, **kwargs)

    def _low_step(self, *args, **kwargs):
        before = self._pose()[0]
        observations, reward, done, info = super().step(*args, **kwargs)
        return self._map_step(_action_id(kwargs), before, observations, done), reward, done, info

    def planner_pose(self):
        """study.localise: agent pose, the episode origin and cell size of the map, and the
        source position. The source position is privileged: only the true-goal ceiling
        (evaluate --planner true) and per-episode diagnostics read it, never the belief agent."""
        sim = self.habitat_env.sim
        node, (x, z), heading = self._pose()
        goal = sim.graph.nodes[sim._source_position_index]["point"]
        # level: broadband level (dB) of the current observation (study.spatial_map.level_db; agent-observable)
        return {"x": x, "z": z, "heading": heading, "origin": list(self._origin), "cell": self._cell,
                "goal": [float(goal[0]), float(goal[2])], "level": float(self._levels.get(node, 0.0))}

    def planner_action(self, target):
        """Next low-level action (1 forward, 2 left, 3 right) of the map planner
        (study.waypoints._plan, agent's own map only) towards world point target=(x, z), or -1 when
        the agent already stands in the target cell or the planner finds no path."""
        if target is None:
            return -1
        node, point, heading = self._pose()
        heading = int(round(heading / 90.0)) * 90 % 360
        here, goal = self._cell_of(point), self._world_cell(*target)
        if here == goal:
            return -1
        if self._planner_graph:  # privileged ceiling: shortest path on the simulator's graph
            nxt = self._graph_next(node, target)
        else:
            nxt = self._plan(here, goal)
        if nxt is None:
            return -1
        if self._scan_radius > 0 and not self._planner_graph:
            turn = self._scan_turn(here, heading)
            if turn is not None:
                return turn
        want = {(1, 0): 0, (0, 1): 90, (-1, 0): 180, (0, -1): 270}.get((nxt[0] - here[0], nxt[1] - here[1]))
        if want is None:
            return -1
        turn = (want - heading) % 360
        return 1 if turn == 0 else (2 if turn == 270 else 3)

    def _scan_turn(self, here, heading):
        """STUDY_PLANNER_SCAN_RADIUS R (2026-12-10): before following a planned path that crosses
        cells the depth map has never seen, turn in place until depth has been seen from all four
        headings at this cell, unless a fully scanned cell lies within Manhattan distance < R.
        Turns add steps but no path length. Returns 2 (left) / 3 (right) or None."""
        known = {self._cell_of(p) for p in self._points.values()} | self._free | self._obstacle
        if all(c in known for c in self._plan_path[1:]):
            return None
        for cell, seen in self._looked.items():
            if len(seen) == 4 and abs(cell[0] - here[0]) + abs(cell[1] - here[1]) < self._scan_radius:
                return None
        unseen = {0, 90, 180, 270} - self._looked.get(here, set())
        if not unseen:
            return None
        if (heading - 90) % 360 in unseen:  # left lowers the pose heading (see the turn rule below)
            return 2
        return 3 if (heading + 90) % 360 in unseen else 2

    def path_waypoint(self, ahead_m=4.0):
        """Privileged diagnostic (evaluate --far-path-sim): world (x, z) of the node about ahead_m metres
        along the simulator's shortest path from the agent to the source (the source if closer)."""
        import networkx as nx

        sim = self.habitat_env.sim
        node, src = sim._receiver_position_index, sim._source_position_index
        try:
            path = nx.shortest_path(sim.graph, node, src)
        except nx.NetworkXNoPath:
            p = sim.graph.nodes[src]["point"]
            return [float(p[0]), float(p[2])]
        walked, prev = 0.0, sim.graph.nodes[node]["point"]
        for n in path[1:]:
            p = sim.graph.nodes[n]["point"]
            walked += float(np.hypot(p[0] - prev[0], p[2] - prev[2]))
            prev = p
            if walked >= ahead_m:
                break
        return [float(prev[0]), float(prev[2])]

    def _graph_next(self, node, target):
        """Next cell on a shortest path over the simulator's navigation graph from node to the
        same-floor node nearest target (privileged; STUDY_PLANNER_GRAPH ceiling only)."""
        import networkx as nx

        sim = self.habitat_env.sim
        y = float(sim.graph.nodes[node]["point"][1])
        best, goal = float("inf"), None
        for n, data in sim.graph.nodes(data=True):
            p = data["point"]
            if abs(float(p[1]) - y) < 1.0:
                d = (float(p[0]) - target[0]) ** 2 + (float(p[2]) - target[1]) ** 2
                if d < best:
                    best, goal = d, n
        if goal is None or goal == node:
            return None
        try:
            path = nx.shortest_path(sim.graph, node, goal)
        except nx.NetworkXNoPath:
            return None
        p = sim.graph.nodes[path[1]]["point"]
        return self._world_cell(float(p[0]), float(p[2]))


class EpisodeWeightedSceneIterator(EpisodeIterator):
    """Habitat's iterator stays on one scene for ~MAX_SCENE_REPEAT_STEPS (1e4 +-20%) steps and
    then rotates to the next scene, so every scene gets about the same training time however
    many episodes it holds. On MP3D the long routes sit in a few large scenes: >20 m routes are
    43% of training episodes but ~13% of scene-equal time, vs 52% of test_telephone
    (2026-12-07 analysis). Here each forced switch instead draws the next scene with
    probability proportional to its episode count in this worker (the current scene may be
    drawn again), so training time per scene follows the dataset's own episode distribution.
    Episode order inside a scene is unchanged. Draws use Python's `random`, which is seeded per
    worker and saved/restored with the worker snapshot; the weights are an attribute and so
    travel in the snapshot's iterator_state."""

    @classmethod
    def install(cls, cursor):
        if type(cursor) is not EpisodeIterator:
            raise TypeError("expected habitat's EpisodeIterator, got {}".format(type(cursor)))
        if not cursor.group_by_scene or cursor.max_scene_repetition_steps <= 0:
            raise ValueError("scene weighting needs GROUP_BY_SCENE and MAX_SCENE_REPEAT_STEPS")
        cursor.__class__ = cls
        cursor._scene_weights = dict(Counter(ep.scene_id for ep in cursor.episodes))
        cursor._forced_scene_switch()  # the first scene is drawn with the same weights

    def _forced_scene_switch(self):
        groups = [list(g) for _, g in itertools.groupby(self._iterator, key=lambda e: e.scene_id)]
        if groups:
            weights = [self._scene_weights[g[0].scene_id] for g in groups]
            k = random.choices(range(len(groups)), weights=weights)[0]
            groups = [groups[k]] + groups[:k] + groups[k + 1:]
        self._iterator = iter(list(itertools.chain.from_iterable(groups)))
        # A redrawn current scene is not a scene change for __next__, so reset the counters
        # here (0 = the next returned episode is the first of this visit).
        self._rep_count = 0
        self._step_count = 0


class StudyEnv(WaypointMixin, SpatialMapMixin, AudioNavRLEnv):
    def __init__(self, config, dataset=None):
        # Training-only source-gain augmentation: every episode scales the source sound by
        # a gain drawn uniformly in [-R, +R] dB (R = STUDY_GAIN_AUG_DB, 0 disables). Absolute
        # loudness then no longer identifies distance, while interaural and step-to-step
        # level changes are unaffected. The gain stream is seeded from the worker seed only.
        self._gain_range_db = float(config.get("STUDY_GAIN_AUG_DB", 0.0))
        self._gain = 1.0
        self._forced_gain = None
        self._gain_rng = None
        # Training-only novelty bonus (STUDY_NOVELTY_BONUS, 0 disables): +bonus the first time
        # in an episode the agent reaches a navigation node. Validation/test environments are
        # built by make_evaluation_worker and never add it.
        self._novelty = float(config.get("STUDY_NOVELTY_BONUS", 0.0))
        self._visited = set()
        super().__init__(config, dataset)
        self._map_init(config)
        self._waypoint_init(config)
        if config.get("STUDY_SCENE_WEIGHTING", "") == "episodes":
            EpisodeWeightedSceneIterator.install(self.habitat_env.episode_iterator)
        elif config.get("STUDY_SCENE_WEIGHTING", ""):
            raise ValueError(config.STUDY_SCENE_WEIGHTING)
        self.history = []
        self.by_index = tuple(sorted(self.habitat_env.episodes, key=episode_id))
        self.by_id = {episode_id(ep): i for i, ep in enumerate(self.by_index)}
        if len(self.by_id) != len(self.by_index):
            raise ValueError("Replica episode IDs must be unique within each scene")

    def seed(self, seed=None):
        super().seed(seed)
        if self._gain_range_db > 0:
            self._gain_rng = np.random.default_rng([int(seed), 0x6A1])

    def _augment(self, observations):
        if self._gain == 1.0:
            return observations
        observations = dict(observations)  # never modify the simulator's cached arrays
        if "spectrogram" in observations:
            # The spectrogram is log1p of block-averaged STFT magnitudes, which are linear
            # in the waveform, so a waveform gain g maps it exactly to log1p(g * expm1(s)).
            spectrogram = observations["spectrogram"]
            observations["spectrogram"] = np.log1p(
                self._gain * np.expm1(spectrogram)).astype(spectrogram.dtype)
        if "audiogoal" in observations:
            observations["audiogoal"] = (observations["audiogoal"] * self._gain).astype(
                observations["audiogoal"].dtype)
        return observations

    def reset(self):
        self.history = []
        if self._gain_range_db > 0:
            if self._forced_gain is not None:
                self._gain = self._forced_gain
            else:
                if self._gain_rng is None:
                    raise RuntimeError("Gain augmentation requires seed() before reset()")
                db = self._gain_rng.uniform(-self._gain_range_db, self._gain_range_db)
                self._gain = float(10.0 ** (db / 20.0))
        observations = self._waypoint_observe(self._map_reset(self._augment(super().reset())))
        if self._novelty > 0:
            self._visited = {self.habitat_env.sim._receiver_position_index}
        return observations

    def step(self, *args, **kwargs):
        if self.waypoints_on:  # history keeps the low-level actions, so resume-by-replay works
            return self._waypoint_step(kwargs["action"])
        return self._low_step(*args, **kwargs)

    def _low_step(self, *args, **kwargs):
        action = kwargs["action"]
        self.history.append(int(action["action"] if isinstance(action, dict) else action))
        before = self._pose()[0] if self._map_on else None
        observations, reward, done, info = super().step(*args, **kwargs)
        observations = self._map_step(self.history[-1], before, self._augment(observations), done)
        if self._novelty > 0:
            node = self.habitat_env.sim._receiver_position_index
            if node not in self._visited:
                self._visited.add(node)
                reward += self._novelty
        return observations, reward, done, info

    def expert_action(self):
        if self.waypoints_on:  # waypoint DAgger: the privileged waypoint (training labels only)
            return self.oracle_waypoint()
        action = self.habitat_env.sim.get_oracle_action()
        if action is None:
            raise RuntimeError("No oracle action for this training transition")
        return int(action)

    def expert_action_closed_loop(self):
        """Shortest-path action from the agent's *current* node and heading (state
        dependent), using the same geometry as the simulator's compute_oracle_actions.
        The simulator's get_oracle_action replays a list computed at episode start, which
        is only valid while the expert itself is driving; DAgger needs this version."""
        if self.waypoints_on:  # waypoint DAgger: the privileged waypoint (training labels only)
            return self.oracle_waypoint()
        import networkx as nx
        sim = self.habitat_env.sim
        here, goal = sim._receiver_position_index, sim._source_position_index
        if here == goal:
            return 0  # STOP
        key = (sim.current_scene_name, here, goal)  # node ids are per scene
        cache = self.__dict__.setdefault("_next_node_cache", {})
        if key not in cache:
            cache[key] = nx.shortest_path(sim.graph, source=here, target=goal)[1]
        p1 = sim.graph.nodes[here]["point"]
        p2 = sim.graph.nodes[cache[key]]["point"]
        direction = int(np.around(np.rad2deg(np.arctan2(p2[2] - p1[2], p2[0] - p1[0])))) % 360
        turn = (direction - sim.get_orientation()) % 360
        if turn == 0:
            return 1  # MOVE_FORWARD
        if turn == 270:
            return 2  # TURN_LEFT
        return 3  # TURN_RIGHT (90 degrees, or the first of two for 180)

    def trace(self):
        rng = (random.getstate(), np.random.get_state(), torch.get_rng_state().numpy())
        if self._gain_rng is not None:
            rng = rng + (self._gain, self._gain_rng.bit_generator.state)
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
        snapshot = {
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
        if self._gain_rng is not None:  # only with augmentation: older snapshots unchanged
            snapshot["gain"] = self._gain
            snapshot["gain_rng"] = self._gain_rng.bit_generator.state
        return snapshot

    def restore(self, snapshot):
        env = self.habitat_env
        cursor = env.episode_iterator
        # Replaying one in-progress episode also reconstructs task measures,
        # simulator orientation, current reward distance, and oracle cursor.
        env.episode_iterator = iter((self.by_index[snapshot["current"]],))
        if self._gain_rng is not None:
            self._forced_gain = snapshot["gain"]  # replay with the episode's own gain
        observations = self.reset()
        self._forced_gain = None
        for action in snapshot["actions"]:
            observations, _, done, _ = self._low_step(action=action)
            if done:
                raise RuntimeError("Resume replay reached a terminal step")
        if self._gain_rng is not None:
            self._gain_rng.bit_generator.state = snapshot["gain_rng"]
        for key, value in snapshot["iterator_state"].items():
            setattr(cursor, key, value)
        cursor.episodes = [self.by_index[i] for i in snapshot["cycle"]]
        cursor._iterator = iter([self.by_index[i] for i in snapshot["remaining"]])
        env.episode_iterator = cursor
        random.setstate(snapshot["python_rng"])
        np.random.set_state(snapshot["numpy_rng"])
        torch.set_rng_state(torch.from_numpy(snapshot["torch_rng"]))
        return self._waypoint_observe(observations)
