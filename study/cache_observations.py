"""Cache upstream Habitat RGB and depth at the SoundSpaces Replica graph nodes."""

import argparse
import os
import pickle
import time
from pathlib import Path

import numpy as np
from habitat_sim.utils.common import quat_from_angle_axis

from soundspaces.simulator import SoundSpacesSim
from study.configuration import replica_config


def cache_scene(scene, root):
    output = root / "replica" / f"{scene}.pkl"
    if output.is_file():
        return
    started = time.monotonic()
    print(f"Opening Replica scene {scene}", flush=True)
    mesh = Path("data/scene_datasets/replica") / scene / "habitat/mesh_semantic.ply"
    config = replica_config(root, root, rendered=False).TASK_CONFIG.SIMULATOR.clone()
    config.defrost()
    config.SCENE = str(mesh)
    config.freeze()
    simulator = SoundSpacesSim(config)
    frames = {}
    try:
        graph = simulator.graph
        for node, data in graph.nodes(data=True):
            position = list(data["point"])
            for degrees in (0, 90, 180, 270):
                rotation = quat_from_angle_axis(np.deg2rad(degrees), np.array([0, 1, 0]))
                if not simulator.set_agent_state(position, rotation):
                    raise RuntimeError(f"Could not render {scene} node {node} at {degrees} degrees")
                raw = simulator._sim.get_sensor_observations()
                frames[(node, degrees)] = {
                    sensor: np.array(raw[sensor], copy=True) for sensor in ("rgb", "depth")
                }
        if len(frames) != 4 * graph.number_of_nodes():
            raise RuntimeError(f"Incomplete observations for {scene}")
    finally:
        simulator.close()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(f".{os.getpid()}.part")
    with temporary.open("wb") as stream:
        pickle.dump(frames, stream, protocol=4)
    os.replace(temporary, output)
    print(f"{scene} {len(frames)} frames {output.stat().st_size} bytes "
          f"{time.monotonic() - started:.2f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--scenes", nargs="*")
    args = parser.parse_args()
    scenes = args.scenes or sorted(p.name for p in Path("data/metadata/replica").iterdir()
                                   if p.is_dir())
    for scene in scenes:
        cache_scene(scene, args.cache)


if __name__ == "__main__":
    main()
