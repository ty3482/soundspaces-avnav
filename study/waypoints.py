"""Waypoint actions executed by a planner on the agent's own map (2026-12-07).

Why: failed long, wall-bending routes end as far from the goal as they started; the agent
circles near the start (trace analysis, both tasks) although its map records visits and
blocked moves. The reactive policy has to learn obstacle avoidance and backtracking from
reward over hundreds of 1 m / 90 deg actions. Map-based methods that lead on the heard task
(AV-WaN) let the policy choose a waypoint and execute it with a shortest-path planner. Here
the same split is applied to our policy and map.

Action space: a SIDE x SIDE egocentric grid of cells (default 9 x 9 at the navigation grid
spacing, the agent at the centre facing up, as in the spatial map). The centre cell is STOP;
any other cell is a waypoint. A waypoint is executed with low-level actions (MOVE_FORWARD /
TURN_LEFT / TURN_RIGHT) until the agent reaches it, the planner finds no path, the episode
ends or MAX_LOW low-level steps have been taken; every low-level step counts against the
episode's 500-step limit and its reward is summed into the waypoint's reward.

Planner: Dijkstra over world cells (offsets from the episode start, as in the spatial map) in a
window around the agent, 4-connected. It uses only what the agent has experienced: a move is
impossible across an edge where a MOVE_FORWARD was blocked (map bumps); entering a cell costs
1 if visited or seen as floor (depth), OBSTACLE_COST if depth saw an obstacle there and the
agent never stood there, UNKNOWN_COST otherwise (optimistic: unknown space is assumed free).
No simulator graph or geodesic information is used.

Options (2026-12-07, after the first runs learned far slower than the reactive policy; AV-WaN
masks waypoints on cells its map shows as obstacles and executes at most 10 low-level steps):
STUDY_WAYPOINT_MASK adds an observation `waypoint_mask` (1 = selectable) that the policy uses
to exclude waypoints on cells that depth saw as obstacles and the agent never stood on (STOP
always selectable); STUDY_WAYPOINT_MAX_LOW overrides MAX_LOW. Defaults keep the first runs'
behaviour.

STUDY_WAYPOINT_PRIMITIVES (2026-12-08) appends MOVE_FORWARD / TURN_LEFT / TURN_RIGHT as three
single-step actions after the grid (STOP stays the centre cell), so one policy can mix reactive
steps (precise final approach) with waypoints (long detours).

STUDY_WAYPOINT_SMDP_GAMMA (2026-12-08) makes the return semi-Markov: rewards inside a waypoint are
discounted per low step and training discounts across a decision by gamma**low_steps, so a
waypoint is not favoured merely because it spends several low steps in one decision.
"""

import heapq

import numpy as np
from gym import spaces

STOP, FORWARD, LEFT, RIGHT = 0, 1, 2, 3
WINDOW, MAX_LOW = 30, 20
MASK_KEY = "waypoint_mask"
OBSTACLE_COST, UNKNOWN_COST = 8.0, 1.5
_DIRS = {0: (1, 0), 90: (0, 1), 180: (-1, 0), 270: (0, -1)}  # heading (deg) -> world cell step


class ActionSpace(spaces.Discrete):
    """Discrete waypoint space. Named ActionSpace on purpose: upstream RolloutStorage detects
    discrete (single integer, long) actions by this class name (habitat's ActionSpace)."""


class WaypointMixin:
    """Requires SpatialMapMixin (map on) and a low-level step method `_low_step`."""

    def _waypoint_init(self, config):
        self._wp_side = int(config.get("STUDY_WAYPOINTS", 0))
        if not self._wp_side:
            return
        if self._wp_side % 2 != 1 or not self._map_on:
            raise ValueError("waypoints need an odd side and the spatial map")
        # primitives: 3 extra actions after the grid (MOVE_FORWARD, TURN_LEFT, TURN_RIGHT as single
        # low-level steps), so the policy can act reactively and use waypoints where they pay off
        self._wp_prims = bool(config.get("STUDY_WAYPOINT_PRIMITIVES", False))
        self.action_space = ActionSpace(self._wp_side ** 2 + (3 if self._wp_prims else 0))
        self._wp_max_low = int(config.get("STUDY_WAYPOINT_MAX_LOW", MAX_LOW))
        # SMDP: discount the low-level rewards inside a waypoint by gamma per low step and report
        # the number of low steps (info["low_steps"]) so training discounts the next value by
        # gamma**low_steps; 0 keeps the per-decision behaviour of the earlier runs.
        self._wp_gamma = float(config.get("STUDY_WAYPOINT_SMDP_GAMMA", 0.0))
        self._wp_mask_on = bool(config.get("STUDY_WAYPOINT_MASK", False))
        if self._wp_mask_on:
            self.observation_space.spaces[MASK_KEY] = spaces.Box(
                low=0.0, high=1.0, shape=(self.action_space.n,), dtype=np.float32)

    def _waypoint_observe(self, observations):
        """Add the selectable-waypoint mask to an observation (no-op unless the mask is on)."""
        if not (self.waypoints_on and self._wp_mask_on):
            return observations
        _, point, heading = self._pose()
        visited_cells = {self._cell_of(p) for p in self._points.values()}
        mask = np.ones(self.action_space.n, dtype=np.float32)
        for action in range(self._wp_side ** 2):
            if action == self._wp_side ** 2 // 2:
                continue
            cell = self._target(action, point, heading)
            if cell in self._obstacle and cell not in visited_cells:
                mask[action] = 0.0
        observations[MASK_KEY] = mask
        return observations

    def oracle_waypoint(self):
        """Privileged waypoint: diagnostic upper bound of the waypoint execution layer
        (evaluate --oracle-waypoints) and the label source for waypoint DAgger (*_wpd, training
        only; the policy never observes it).

        Uses privileged simulator information: among the selectable waypoints, the one whose
        cell holds the same-floor graph node nearest the goal (hops on the navigation graph,
        1 m spacing); STOP once the agent stands on the goal node. Execution is unchanged
        (the same planner on the agent's own map), so the score bounds what any waypoint
        policy can reach with this executor.
        """
        import networkx as nx

        sim = self.habitat_env.sim
        node, point, heading = self._pose()
        goal, centre = sim._source_position_index, self._wp_side ** 2 // 2
        if node == goal:
            return centre
        key = (goal, tuple(self._origin))
        if getattr(self, "_oracle_key", None) != key:
            graph = sim.graph.reverse(copy=False) if sim.graph.is_directed() else sim.graph
            self._oracle_key = key
            self._oracle_dist = nx.single_source_shortest_path_length(graph, goal)
            self._oracle_cells = {}
            for n, d in self._oracle_dist.items():
                p = sim.graph.nodes[n]["point"]
                cell = self._cell_of((float(p[0]), float(p[2])))
                self._oracle_cells.setdefault(cell, []).append((float(p[1]), d))
        y = float(sim.graph.nodes[node]["point"][1])
        mask = self._waypoint_observe({}).get(MASK_KEY) if self._wp_mask_on else None
        best, choice, fallback = self._oracle_dist.get(node, float("inf")), None, (float("inf"), None)
        for action in range(self._wp_side ** 2):
            if action == centre or (mask is not None and mask[action] < 0.5):
                continue
            here = [d for height, d in self._oracle_cells.get(self._target(action, point, heading), ())
                    if abs(height - y) < 1.0]
            if not here:
                continue
            d = min(here)
            if d < best:
                best, choice = d, action
            if d < fallback[0]:
                fallback = (d, action)
        if choice is None:
            choice = fallback[1] if fallback[1] is not None else (centre + 1) % self._wp_side ** 2
        return int(choice)

    @property
    def waypoints_on(self):
        return bool(getattr(self, "_wp_side", 0))

    def _cell_of(self, point):
        return self._world_cell(point[0], point[1])

    def _target(self, action, point, heading):
        half = self._wp_side // 2
        ahead, right = half - action // self._wp_side, action % self._wp_side - half
        f = np.array((np.cos(np.deg2rad(heading)), np.sin(np.deg2rad(heading))))
        r = np.array((np.cos(np.deg2rad(heading + 90)), np.sin(np.deg2rad(heading + 90))))
        here = self._cell_of(point)
        d = ahead * f + right * r
        return here[0] + int(np.rint(d[0])), here[1] + int(np.rint(d[1]))

    def _blocked_edges(self):
        out = set()
        for node, heading in self._bumps:
            cell = self._cell_of(self._points[node])
            step = _DIRS[int(round(heading / 90.0)) * 90 % 360]
            out.add((cell, (cell[0] + step[0], cell[1] + step[1])))
        return out

    def _plan(self, start, goal):
        """First step (next cell) of a cheapest path start -> goal, or None."""
        visited_cells = {self._cell_of(p) for p in self._points.values()}
        blocked = self._blocked_edges()
        lo = (min(start[0], goal[0]) - WINDOW, min(start[1], goal[1]) - WINDOW)
        hi = (max(start[0], goal[0]) + WINDOW, max(start[1], goal[1]) + WINDOW)

        def cost(cell):
            if cell in visited_cells or (cell in self._free and cell not in self._obstacle):
                return 1.0
            if cell in self._obstacle:
                return getattr(self, "_obstacle_cost", OBSTACLE_COST)
            return getattr(self, "_unknown_cost", UNKNOWN_COST)

        edge_cost = getattr(self, "_edge_cost", 0.0)
        if edge_cost > 0:  # STUDY_PLANNER_EDGE_COST (study.spatial_map): depth-marked edges not walked
            strong_n = getattr(self, "_edge_strong_n", 0)
            marked = {e: (self._edge_strong_cost if strong_n and n >= strong_n else edge_cost)
                      for e, n in self._edges_seen.items() if e not in self._traversed}

        best = {start: 0.0}
        first = {start: None}
        prev = {start: None}
        heap = [(0.0, start)]
        while heap:
            d, cell = heapq.heappop(heap)
            if cell == goal:
                path, c = [], cell
                while c is not None:
                    path.append(c)
                    c = prev[c]
                self._plan_path = path[::-1]  # start .. goal (read by worker.planner_action's scan)
                return first[cell]
            if d > best.get(cell, float("inf")):
                continue
            for step in _DIRS.values():
                nxt = (cell[0] + step[0], cell[1] + step[1])
                if not (lo[0] <= nxt[0] <= hi[0] and lo[1] <= nxt[1] <= hi[1]):
                    continue
                if (cell, nxt) in blocked:
                    continue
                nd = d + cost(nxt)
                if edge_cost > 0:
                    nd += marked.get((cell, nxt) if cell <= nxt else (nxt, cell), 0.0)
                if nd < best.get(nxt, float("inf")):
                    best[nxt] = nd
                    first[nxt] = nxt if cell == start else first[cell]
                    prev[nxt] = cell
                    heapq.heappush(heap, (nd, nxt))
        return None

    def _waypoint_step(self, action):
        action = int(action["action"] if isinstance(action, dict) else action)
        if action >= self._wp_side ** 2:  # primitive single step (STUDY_WAYPOINT_PRIMITIVES)
            low = (FORWARD, LEFT, RIGHT)[action - self._wp_side ** 2]
            observations, reward, done, info = self._low_step(action=low)
            return self._waypoint_observe(observations), reward, done, self._steps_info(info, 1)
        if action == self._wp_side ** 2 // 2:
            observations, reward, done, info = self._low_step(action=STOP)
            return self._waypoint_observe(observations), reward, done, self._steps_info(info, 1)
        _, point, heading = self._pose()
        goal = self._target(action, point, heading)
        total, result, taken = 0.0, None, 0
        for _ in range(self._wp_max_low):
            _, point, heading = self._pose()
            heading = int(round(heading / 90.0)) * 90 % 360
            here = self._cell_of(point)
            if here == goal:
                break
            nxt = self._plan(here, goal)
            if nxt is None:
                break
            want = {v: k for k, v in _DIRS.items()}[(nxt[0] - here[0], nxt[1] - here[1])]
            turn = (want - heading) % 360
            low = FORWARD if turn == 0 else (LEFT if turn == 270 else RIGHT)
            result = self._low_step(action=low)
            total += result[1] * (self._wp_gamma ** taken if self._wp_gamma else 1.0)
            taken += 1
            if result[2]:
                break
        if result is None:  # already there or no path: spend one step turning (never a no-op)
            result = self._low_step(action=RIGHT)
            total += result[1]
            taken = 1
        observations, _, done, info = result
        return self._waypoint_observe(observations), total, done, self._steps_info(info, taken)

    def _steps_info(self, info, taken):
        if not self._wp_gamma:
            return info
        info = dict(info)
        info["low_steps"] = taken
        return info
