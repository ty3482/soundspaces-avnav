"""Collect (binaural cues, true source polar position) pairs for a stand-alone sound-source
localiser (study.loc_fit), on Replica or MP3D splits.

Why: the aux goal head localises well in the 9 Replica training scenes (median bearing error
3-9 deg in apartment_0 / hotel_0) but fails in the unseen val scene apartment_2 (19-104 deg),
i.e. a scene-generalisation gap. A localiser trained on cues from many more scenes (MP3D has
59 training scenes) may generalise better; this script produces its data.

Walk (as study.probe_audio): per episode, 70% closed-loop shortest-path step towards the
source, 30% random (forward 0.6, left 0.2, right 0.2), rng seeded by the episode id, so the
trajectory depends only on geometry, never on the audio. Every step records
  cues16  study.features.BinauralCues on the waveform resampled to 16 kHz (MP3D's rate; the
          same 24 bands 100 Hz - 7.6 kHz for both datasets)
  cues    the same cues at the native rate (44.1 kHz Replica / 16 kHz MP3D)
  dist    Euclidean receiver-source distance (m) from the scene graph
  bearing source bearing relative to the agent heading (rad), atan2 world bearing minus the
          simulator orientation (study.probe_audio.ground_truth convention)
  scene, episode index, step.
Usage: python -m study.loc_data --dataset replica --split train_multiple [--split-path F]
       --episodes N --steps T --out DIR
"""

import argparse
import zlib
from math import gcd
from pathlib import Path

import numpy as np
import torch
from scipy.signal import resample_poly

from study.configuration import replica_config
from study.features import BinauralCues
from study.probe_audio import expert_step
from study.worker import episode_id, make_evaluation_worker


PATH_STEPS = (2, 4, 8)  # graph nodes along the shortest path (0.5 m Replica / 1 m MP3D per node)


def truth(sim):
    """Euclidean distance and relative bearing of the source, plus (2026-12-09) the relative
    bearing of the node PATH_STEPS nodes along the shortest receiver->source path (the source itself
    if the path is shorter) and the geodesic length in nodes: the 'propagation path' targets."""
    import networkx as nx
    here, goal = sim._receiver_position_index, sim._source_position_index
    p1, p2 = sim.graph.nodes[here]["point"], sim.graph.nodes[goal]["point"]
    dist = float(np.hypot(p2[0] - p1[0], p2[2] - p1[2]))
    heading = np.deg2rad(sim.get_orientation())
    def rel(p):
        world = np.arctan2(p[2] - p1[2], p[0] - p1[0])
        return float((world - heading + np.pi) % (2 * np.pi) - np.pi)
    path = nx.shortest_path(sim.graph, here, goal)
    along = [rel(sim.graph.nodes[path[min(k, len(path) - 1)]]["point"]) if len(path) > 1 else 0.0 for k in PATH_STEPS]
    return dist, rel(p2), along, len(path) - 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("replica", "mp3d"), required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--split-path")
    parser.add_argument("--cache", required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    label = f"{args.dataset}-{args.split}"
    config = replica_config(args.out / f"env-{label}", args.cache, args.split, split_path=args.split_path,
                            seed=2027, workers=1, waveform="both", dataset=args.dataset)
    from habitat.datasets import make_dataset
    dataset = make_dataset(config.TASK_CONFIG.DATASET.TYPE, config=config.TASK_CONFIG.DATASET)
    every = sorted(episode_id(e) for e in dataset.episodes)
    keys = every[:: max(1, len(every) // args.episodes)][: args.episodes]  # spread over scenes
    env = make_evaluation_worker(config, ("episode", keys), 0)
    rate = 44100 if args.dataset == "replica" else 16000
    native = BinauralCues("cpu", rate=rate)
    common = BinauralCues("cpu", rate=16000)
    g = gcd(16000, rate)
    rows = {k: [] for k in ("cues", "cues16", "dist", "bearing", "path_bearing", "geo_nodes", "scene", "episode", "step")}
    with torch.no_grad():
        for index in range(len(keys)):
            obs = env.reset()
            key = episode_id(env.habitat_env.current_episode)
            scene = Path(key[0]).parts[-2] if args.dataset == "mp3d" else Path(key[0]).parts[-3]
            rng = np.random.default_rng(zlib.crc32(repr(key).encode()))
            sim = env.habitat_env.sim
            for step in range(args.steps):
                wave = np.asarray(obs["audiogoal"], dtype=np.float64)  # (2, samples)
                w16 = wave if rate == 16000 else resample_poly(wave, 16000 // g, rate // g, axis=-1)
                rows["cues"].append(native(torch.from_numpy(wave)[None].float())[0].numpy())
                rows["cues16"].append(common(torch.from_numpy(np.ascontiguousarray(w16))[None].float())[0].numpy())
                dist, bearing, along, nodes = truth(sim)
                rows["dist"].append(dist)
                rows["bearing"].append(bearing)
                rows["path_bearing"].append(along)
                rows["geo_nodes"].append(nodes)
                rows["scene"].append(scene)
                rows["episode"].append(index)
                rows["step"].append(step)
                expert = expert_step(sim)
                if expert is None or rng.random() < 0.3:
                    action = int(rng.choice([1, 2, 3], p=[0.6, 0.2, 0.2]))
                else:
                    action = expert
                obs, _, done, _ = env.step(action=action)
                if done:
                    break
    env.close()
    out = {k: np.asarray(v) for k, v in rows.items()}
    np.savez_compressed(args.out / f"loc-{label}.npz", **out)
    print(label, {k: v.shape for k, v in out.items()}, "scenes", sorted(set(out["scene"].tolist())))


if __name__ == "__main__":
    main()
