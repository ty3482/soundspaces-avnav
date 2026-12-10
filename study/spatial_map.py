"""Egocentric spatial memory built from the agent's own motion (no goal information).

Bottleneck (2026-12-03 analysis): with good binaural audio the remaining SPL loss is mostly
timeouts (looping), detours around walls and stopping far from the goal; greedy decoding
halves SPL because a deterministic policy without memory of visited places loops. The map
below records only what the agent itself experienced, as raw measurements; how to use it is
learned by the policy (a small CNN, study.policy.MapCNN).

Pose = the agent's current graph node and heading in the discrete Replica simulator, i.e.
perfect odometry (the standard assumption of map-based audio-visual navigation, e.g. AV-WaN).
Grid: SIZE x SIZE cells (31, or STUDY_SPATIAL_MAP_SIZE, e.g. 63 for the "wide" variants) of the navigation grid spacing (Replica 0.5 m, MP3D 1.0 m), centred on the agent, rotated
so that the agent faces up (row decreasing = ahead, column increasing = to the right).
Channels:
  0 visits   log1p(number of steps the agent spent at the node of that cell)
  1 bumps    1 where a MOVE_FORWARD did not change the node (blocked edge), marked on the cell
             ahead of the node in the attempted direction
  2 level    audio level heard at that node minus the level heard now (dB / 10, clipped to
             +-3); 0 for cells never visited. Level = 10 log10 of the mean square of the
             binaural waveform (or of expm1 of the spectrogram when no waveform is observed).
With STUDY_SPATIAL_MAP_DEPTH (bin_*_mapd variants) two more channels come from the depth
image (128 x 128, 90 deg HFOV, floor measured 1.10 m below the camera, depth normalised over
0-10 m), every 4th pixel back-projected and accumulated over the episode in world cells:
  3 obstacle  1 where a seen point lies 0.25-1.5 m above the floor (walls, furniture)
  4 free      1 where a seen point lies below 0.12 m (floor) and no obstacle was seen
The map is a deterministic function of the episode's action sequence and observations, so
resume-by-replay (StudyEnv.restore) reconstructs it exactly.
"""

import numpy as np
from gym import spaces

SIZE, KEY = 31, "spatial_map"  # default side; STUDY_SPATIAL_MAP_SIZE overrides (odd)
# The config places the camera 1.25 m above the agent, but floor pixels in Replica put the floor
# 1.06-1.20 m (median 1.10) below the camera (the navigation nodes sit above the floor), so
# heights are measured from 1.10 m below the camera and the bands leave >= 0.13 m margin.
CAMERA_HEIGHT, MAX_DEPTH, HFOV, STRIDE = 1.10, 10.0, 90.0, 4
OBSTACLE_BAND, FLOOR_TOP = (0.25, 1.5), 0.12
EDGE_ALONG, EDGE_ACROSS = 0.3, 0.25  # half-extent (cells) of the box around an edge midpoint (STUDY_PLANNER_EDGE_COST)


def edge_key(a, b):
    """Undirected edge between two adjacent map cells."""
    return (a, b) if a <= b else (b, a)


def depth_edges(u, v):
    """Edges between 4-adjacent lattice cells (integer coordinates) blocked by obstacle points at map
    coordinates (u, v) in cells, with the number of points per edge: a point blocks the edge whose midpoint box (EDGE_ALONG along the edge,
    EDGE_ACROSS across it) contains it."""
    from collections import Counter
    out = Counter()
    u, v = np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64)
    i, j = np.floor(u).astype(int), np.rint(v).astype(int)  # edges (i, j)-(i+1, j)
    keep = (np.abs(u - (i + 0.5)) <= EDGE_ALONG) & (np.abs(v - j) <= EDGE_ACROSS)
    out.update(((a, b), (a + 1, b)) for a, b in zip(i[keep].tolist(), j[keep].tolist()))
    i, j = np.rint(u).astype(int), np.floor(v).astype(int)  # edges (i, j)-(i, j+1)
    keep = (np.abs(v - (j + 0.5)) <= EDGE_ALONG) & (np.abs(u - i) <= EDGE_ACROSS)
    out.update(((a, b), (a, b + 1)) for a, b in zip(i[keep].tolist(), j[keep].tolist()))
    return out  # edge -> number of obstacle points in its box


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
        # cell = the simulator's navigation grid (Replica 0.5 m, MP3D 1.0 m)
        self._cell = float(config.TASK_CONFIG.SIMULATOR.GRID_SIZE)
        self._map_depth = self._map_on and bool(config.get("STUDY_SPATIAL_MAP_DEPTH", False))
        # STUDY_PLANNER_DEPTH (2026-12-09, study.localise): record depth obstacles / floor for the
        # map planner only; the rendered map keeps its 3 channels, so a 3-channel policy still loads
        self._plan_depth = self._map_on and bool(config.get("STUDY_PLANNER_DEPTH", False))
        # STUDY_PLANNER_OBSTACLE_RADIUS (2026-12-09): a depth obstacle point marks its cell only if it
        # lies within this fraction of a cell from the cell centre (navigation nodes sit at centres),
        # so walls beside a traversable node do not mark the node; 0 = any point in the cell
        self._obstacle_radius = float(config.get("STUDY_PLANNER_OBSTACLE_RADIUS", 0.0))
        self._stride = int(config.get("STUDY_PLANNER_DEPTH_STRIDE", STRIDE))  # 2026-12-10: depth pixel subsampling
        # STUDY_PLANNER_EDGE_COST (2026-12-10): walls usually stand between two navigation nodes, i.e. on
        # the edge, so with an obstacle radius they mark no cell and the planner learns of them only by
        # bumping into every edge in turn (val trace: out-and-back detours). A depth obstacle point near the
        # middle of the segment joining two adjacent nodes (EDGE_ALONG / EDGE_ACROSS cells) marks that
        # edge; the map planner adds this cost to crossing a marked edge the agent has not walked. 0 = off.
        self._edge_cost = float(config.get("STUDY_PLANNER_EDGE_COST", 0.0))
        # STUDY_PLANNER_EDGE_STRONG_N / _COST (2026-12-10): an edge whose box received at least N obstacle
        # points in a single frame (a wall face, not clutter) costs STRONG_COST instead; N = 0 = off.
        self._edge_strong_n = int(config.get("STUDY_PLANNER_EDGE_STRONG_N", 0))
        self._edge_strong_cost = float(config.get("STUDY_PLANNER_EDGE_STRONG_COST", 0.0))
        self._size = int(config.get("STUDY_SPATIAL_MAP_SIZE", SIZE))
        assert self._size % 2 == 1, "the map is centred on the agent: odd side length"
        if self._map_on:
            channels = 5 if self._map_depth else 3
            self.observation_space = spaces.Dict({
                **self.observation_space.spaces,
                KEY: spaces.Box(-3.0, float("inf"), (channels, self._size, self._size), dtype=np.float32)})

    def _pose(self):
        sim = self.habitat_env.sim
        node = sim._receiver_position_index
        p = sim.graph.nodes[node]["point"]
        return node, (float(p[0]), float(p[2])), int(sim.get_orientation()) % 360

    def _map_reset(self, observations):
        if not self._map_on:
            return observations
        self._visits, self._levels, self._points, self._bumps = {}, {}, {}, set()
        self._obstacle, self._free = set(), set()
        self._edges_seen, self._traversed = {}, set()  # edge -> max obstacle points in one frame
        self._looked = {}  # cell -> headings (0/90/180/270) the agent has seen depth from there
        self._origin = self._pose()[1]
        return self._map_record(observations)

    def _map_step(self, action, before, observations, done):
        if not self._map_on:
            return observations
        if action == 1 and not done:
            node, _, heading = self._pose()
            if node == before:
                self._bumps.add((node, heading))
            elif self._edge_cost > 0:
                graph = self.habitat_env.sim.graph
                a, b = (graph.nodes[n]["point"] for n in (before, node))
                self._traversed.add(edge_key(self._world_cell(float(a[0]), float(a[2])),
                                             self._world_cell(float(b[0]), float(b[2]))))
        return self._map_record(observations)

    def _map_record(self, observations):
        node, point, heading = self._pose()
        self._visits[node] = self._visits.get(node, 0) + 1
        self._points[node] = point
        level = level_db(observations)
        self._levels[node] = level
        if self._map_depth or self._plan_depth:
            self._project_depth(observations["depth"], point, heading)
            self._looked.setdefault(self._world_cell(*point), set()).add(int(round(heading / 90.0)) * 90 % 360)
        observations = dict(observations)
        observations[KEY] = self._render(point, heading, level)
        return observations

    def _world_cell(self, x, z):
        return (int(np.rint((x - self._origin[0]) / self._cell)), int(np.rint((z - self._origin[1]) / self._cell)))

    def _project_depth(self, depth, here, heading):
        stride = getattr(self, "_stride", STRIDE)
        d = np.asarray(depth, dtype=np.float64)[::stride, ::stride, 0] * MAX_DEPTH
        h, w = np.asarray(depth).shape[:2]
        focal = (w / 2) / np.tan(np.deg2rad(HFOV / 2))
        v, u = np.mgrid[0:h:stride, 0:w:stride]
        valid = (d > 0.05) & (d < MAX_DEPTH * 0.99)
        ahead = d[valid]
        right = (u[valid] + 0.5 - w / 2) / focal * ahead
        height = CAMERA_HEIGHT + (h / 2 - v[valid] - 0.5) / focal * ahead
        f = np.array((np.cos(np.deg2rad(heading)), np.sin(np.deg2rad(heading))))
        r = np.array((np.cos(np.deg2rad(heading + 90)), np.sin(np.deg2rad(heading + 90))))
        wx = here[0] + ahead * f[0] + right * r[0]
        wz = here[1] + ahead * f[1] + right * r[1]
        obstacle = (height > OBSTACLE_BAND[0]) & (height < OBSTACLE_BAND[1])
        floor = height <= FLOOR_TOP
        for x, z in zip(wx[obstacle], wz[obstacle]):
            cell = self._world_cell(x, z)
            if self._obstacle_radius > 0:
                cx = self._origin[0] + cell[0] * self._cell
                cz = self._origin[1] + cell[1] * self._cell
                if np.hypot(x - cx, z - cz) > self._obstacle_radius * self._cell:
                    continue
            self._obstacle.add(cell)
        for x, z in zip(wx[floor], wz[floor]):
            self._free.add(self._world_cell(x, z))
        if self._edge_cost > 0:
            for edge, n in depth_edges((wx[obstacle] - self._origin[0]) / self._cell,
                                       (wz[obstacle] - self._origin[1]) / self._cell).items():
                self._edges_seen[edge] = max(self._edges_seen.get(edge, 0), n)

    def _render(self, here, heading, level):
        size = self._size
        out = np.zeros((5 if self._map_depth else 3, size, size), dtype=np.float32)
        c = size // 2
        f = np.array((np.cos(np.deg2rad(heading)), np.sin(np.deg2rad(heading))))
        r = np.array((np.cos(np.deg2rad(heading + 90)), np.sin(np.deg2rad(heading + 90))))

        def cell(point):
            d = np.asarray(point) - np.asarray(here)
            row, col = c - int(np.rint(d @ f / self._cell)), c + int(np.rint(d @ r / self._cell))
            return (row, col) if 0 <= row < size and 0 <= col < size else None

        for node, count in self._visits.items():
            rc = cell(self._points[node])
            if rc is not None:
                out[0][rc] = np.log1p(count)
                out[2][rc] = np.clip((self._levels[node] - level) / 10.0, -3.0, 3.0)
        for node, h in self._bumps:
            p = self._points[node]
            ahead = (p[0] + self._cell * np.cos(np.deg2rad(h)), p[1] + self._cell * np.sin(np.deg2rad(h)))
            rc = cell(ahead)
            if rc is not None:
                out[1][rc] = 1.0
        if self._map_depth:
            for channel, cells in ((3, self._obstacle), (4, self._free - self._obstacle)):
                if not cells:
                    continue
                ij = np.array(sorted(cells), dtype=np.float64)
                d = np.asarray(self._origin) + ij * self._cell - np.asarray(here)
                rows = c - np.rint(d @ f / self._cell).astype(int)
                cols = c + np.rint(d @ r / self._cell).astype(int)
                keep = (rows >= 0) & (rows < size) & (cols >= 0) & (cols < size)
                out[channel][rows[keep], cols[keep]] = 1.0
        return out
