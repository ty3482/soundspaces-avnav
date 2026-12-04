"""Check the egocentric spatial memory (study.spatial_map) on real Replica episodes.

(1) After reset only the agent's own cell (centre) is visited and the level channel is 0.
(2) After a successful MOVE_FORWARD the previous node appears one cell directly behind
    (row c+1, col c); after a TURN_RIGHT (heading +90 deg, the convention of the expert
    action code) the cell that was behind appears on the right.
(3) A MOVE_FORWARD that does not change the node marks a bump on the cell straight ahead.
(4) StudyEnv.restore (resume by replay) reproduces the map exactly.
(5) The evaluation worker (make_evaluation_worker -> MapEvalEnv) emits the same map
    observation and passes (1)-(3).
"""

import argparse
from pathlib import Path

import numpy as np

from study.configuration import replica_config
from study.spatial_map import KEY, SIZE
from study.worker import MapEvalEnv, StudyEnv, make_evaluation_worker
from ss_baselines.common.env_utils import make_env_fn

C = SIZE // 2


def build(cache, out, waveform=True):
    config = replica_config(out, cache, seed=101, workers=1, waveform=waveform, spatial_map=True)
    return make_env_fn(config, StudyEnv, 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    env = build(args.cache, args.out / "a")
    assert KEY in env.observation_space.spaces
    moved = bumped = turned = 0
    try:
        for _ in range(4):
            obs = env.reset()
            m = obs[KEY]
            assert m.shape == (3, SIZE, SIZE)
            assert np.count_nonzero(m[0]) == 1 and m[0, C, C] > 0 and m[2, C, C] == 0, "reset map"
            for step in range(40):
                before, previous, heading = env._pose()[0], m, env._pose()[2]
                action = 1 if step % 5 else 3  # mostly forward, sometimes turn right
                obs, _, done, _ = env.step(action=action)
                if done:
                    break
                m = obs[KEY]
                after = env._pose()[0]
                if action == 1 and after != before:
                    assert m[0, C + 1, C] > 0, "previous node not directly behind"
                    moved += 1
                elif action == 1:
                    assert m[1, C - 1, C] == 1.0, "bump not marked ahead"
                    bumped += 1
                elif action == 3:
                    assert env._pose()[2] == (heading + 90) % 360, "TURN_RIGHT is not heading +90"
                    if previous[0, C + 1, C] > 0:
                        assert m[0, C, C + 1] > 0 and m[0, C, C - 1] == 0, "behind cell not on the right after a right turn"
                        turned += 1
            snapshot = env.checkpoint()
            expected = obs[KEY] if not done else None
            if expected is not None:
                restored = env.restore(snapshot)
                assert np.array_equal(restored[KEY], expected), "restore changed the map"
    finally:
        env.close()
    assert moved > 0 and bumped > 0 and turned > 0, (moved, bumped, turned)
    config = replica_config(args.out / "b", args.cache, seed=101, workers=1, waveform=True, spatial_map=True)
    scene = env_scene = None
    from habitat.datasets import make_dataset
    dataset = make_dataset(config.TASK_CONFIG.DATASET.TYPE, config=config.TASK_CONFIG.DATASET)
    env_scene = sorted({e.scene_id for e in dataset.episodes})[0]
    ev = make_evaluation_worker(config, ("scene", (env_scene,)), 0)
    try:
        assert isinstance(ev, MapEvalEnv) and KEY in ev.observation_space.spaces
        obs = ev.reset()
        assert np.count_nonzero(obs[KEY][0]) == 1 and obs[KEY][0, C, C] > 0
        before = ev._pose()[0]
        obs, _, done, _ = ev.step(action=1)
        if not done and ev._pose()[0] != before:
            assert obs[KEY][0, C + 1, C] > 0
        elif not done:
            assert obs[KEY][1, C - 1, C] == 1.0
    finally:
        ev.close()
    # depth channels: walls seen in depth should cover the cells where forward moves bumped,
    # and the agent's own visited cells should almost never be marked as obstacles
    config = replica_config(args.out / "c", args.cache, seed=101, workers=1, waveform=True, spatial_map="depth")
    env = make_env_fn(config, StudyEnv, 0)
    hits = bumps = visited_obstacle = visited = 0
    try:
        assert env.observation_space.spaces[KEY].shape[0] == 5
        for _ in range(4):
            obs = env.reset()
            for step in range(60):
                before = env._pose()[0]
                action = 1 if step % 4 else 2 + (step // 4) % 2
                obs, _, done, _ = env.step(action=action)
                if done:
                    break
                m = obs[KEY]
                assert m.shape[0] == 5 and set(np.unique(m[3])) <= {0.0, 1.0}
                visited += int((m[0] > 0).sum())
                visited_obstacle += int(((m[0] > 0) & (m[3] > 0)).sum())
                if action == 1 and env._pose()[0] == before:
                    bumps += 1
                    hits += int(m[3, C - 1, C] > 0)
    finally:
        env.close()
    print(f"depth map: bumps with a seen obstacle ahead {hits}/{bumps}, visited cells marked obstacle {visited_obstacle}/{visited}")
    # 0.5 m cells: nodes often lie ~0.25 m from a wall or furniture, which then shares the
    # node's cell (measured 11.7% with the corrected floor height; 35% with the floor misread)
    assert bumps > 0 and hits / bumps >= 0.6 and visited_obstacle / visited <= 0.15
    print(f"spatial map OK: moved {moved}, bumped {bumped}, turned {turned}")


if __name__ == "__main__":
    main()
