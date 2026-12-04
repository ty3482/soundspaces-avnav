"""Egocentric spatial memory built from the agent's own motion (no goal information).

Bottleneck (2026-12-03 analysis): with good binaural audio the remaining SPL loss is mostly
timeouts (looping), detours around walls and stopping far from the goal; greedy decoding
halves SPL because a deterministic policy without memory of visited places loops. The map
below records only what the agent itself experienced, as raw measurements; how to use it is
learned by the policy (a small CNN, study.policy.MapCNN).

Pose = the agent's current graph node and heading in the discrete Replica simulator, i.e.
perfect odometry (the standard assumption of map-based audio-visual navigation, e.g. AV-WaN).
Grid: SIZE x SIZE cells of CELL metres (Replica's node spacing), centred on the agent, rotated
so that the agent faces up (row decreasing = ahead, column increasing = to the right).
Channels:
  0 visits   log1p(number of steps the agent spent at the node of that cell)
  1 bumps    1 where a MOVE_FORWARD did not change the node (blocked edge), marked on the cell
             ahead of the node in the attempted direction
  2 level    audio level heard at that node minus the level heard now (dB / 10, clipped to
             +-3); 0 for cells never visited. Level = 10 log10 of the mean square of the
             binaural waveform (or of expm1 of the spectrogram when no waveform is observed).
The map is a deterministic function of the episode's action sequence and observations, so
resume-by-replay (StudyEnv.restore) reconstructs it exactly.
"""

import numpy as np
from gym import spaces

SIZE, CELL, KEY = 31, 0.5, "spatial_map"


def level_db(observations):
    if "audiogoal" in observations:
        x = np.asarray(observations["audiogoal"], dtype=np.float64)
        return float(10 * np.log10(np.mean(x * x) + 1e-12))
    s = np.expm1(np.asarray(observations["spectrogram"], dtype=np.float64))
    return float(10 * np.log10(np.mean(s * s) + 1e-12))


class SpatialMapMixin:
    """Mix into an AudioNavRLEnv subclass before it in the MRO; enabled by STUDY_SPATIAL_MAP."""

    def _map_init(self, config):
        self._map_on = bool(config.get("STUDY_SPATIAL_MAP", False))
        if self._map_on:
            self.observation_space = spaces.Dict({
                **self.observation_space.spaces,
                KEY: spaces.Box(-3.0, float("inf"), (3, SIZE, SIZE), dtype=np.float32)})

    def _pose(self):
        sim = self.habitat_env.sim
        node = sim._receiver_position_index
        p = sim.graph.nodes[node]["point"]
        return node, (float(p[0]), float(p[2])), int(sim.get_orientation()) % 360

    def _map_reset(self, observations):
        if not self._map_on:
            return observations
        self._visits, self._levels, self._points, self._bumps = {}, {}, {}, set()
        return self._map_record(observations)

    def _map_step(self, action, before, observations, done):
        if not self._map_on:
            return observations
        if action == 1 and not done:
            node, _, heading = self._pose()
            if node == before:
                self._bumps.add((node, heading))
        return self._map_record(observations)

    def _map_record(self, observations):
        node, point, heading = self._pose()
        self._visits[node] = self._visits.get(node, 0) + 1
        self._points[node] = point
        level = level_db(observations)
        self._levels[node] = level
        observations = dict(observations)
        observations[KEY] = self._render(point, heading, level)
        return observations

    def _render(self, here, heading, level):
        out = np.zeros((3, SIZE, SIZE), dtype=np.float32)
        c = SIZE // 2
        f = np.array((np.cos(np.deg2rad(heading)), np.sin(np.deg2rad(heading))))
        r = np.array((np.cos(np.deg2rad(heading + 90)), np.sin(np.deg2rad(heading + 90))))

        def cell(point):
            d = np.asarray(point) - np.asarray(here)
            row, col = c - int(np.rint(d @ f / CELL)), c + int(np.rint(d @ r / CELL))
            return (row, col) if 0 <= row < SIZE and 0 <= col < SIZE else None

        for node, count in self._visits.items():
            rc = cell(self._points[node])
            if rc is not None:
                out[0][rc] = np.log1p(count)
                out[2][rc] = np.clip((self._levels[node] - level) / 10.0, -3.0, 3.0)
        for node, h in self._bumps:
            p = self._points[node]
            ahead = (p[0] + CELL * np.cos(np.deg2rad(h)), p[1] + CELL * np.sin(np.deg2rad(h)))
            rc = cell(ahead)
            if rc is not None:
                out[1][rc] = 1.0
        return out
