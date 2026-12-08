"""Talk demo: roll out two trained policies on the same never-heard test episodes.

Rollout (GPU, habitat env):
    python -m study.demo_cases rollout --out DIR --cache CACHE --split-path SPLIT \
        --policy ours=RUN_DIR --policy avnav=RUN_DIR --count 8 --pick-seed 0
Each policy runs once per episode with the formal test decoding (actions sampled from
softmax(logits / 1.0)); per-step RGB, position, heading and binaural loudness go to
DIR/<policy>/<scene>-<episode>.pkl. Episodes are a uniform random sample (fixed --pick-seed)
of the split, so the clip is not cherry-picked. With --contrast OURS.json OTHER.json the
sample is drawn instead from the episodes that the formal test (metrics.json of two runs)
scored as reached by the first run and failed by the second; the clip then shows typical
cases of that kind, and the talk states how often it happens. The video itself is drawn by
study/demo_compose.py on CPU.
"""

import argparse
import gzip
import json
import pickle
import random
from pathlib import Path

import numpy as np
import torch
from habitat.datasets import make_dataset

from study.configuration import extras, replica_config, waveform_mode
from study.evaluate import (build_policy, choose_actions, configure_runtime, initial_state,
                            load_policy, run_options)
from study.features import features_for
from study.worker import make_evaluation_worker


class _Spaces:
    def __init__(self, env):
        self.observation_spaces = [env.observation_space]
        self.action_spaces = [env.action_space]


def pick_episodes(split_path, count, seed, contrast=None):
    with gzip.open(split_path, "rt") as f:
        episodes = json.load(f)["episodes"]
    keys = sorted({(Path(e["scene_id"]).parts[0] if "/" in e["scene_id"] else e["scene_id"],
                    str(e["episode_id"])) for e in episodes})
    if contrast:
        first, second = ({(e["scene"], str(e["episode"])): e["success"]
                          for e in json.loads(Path(f).read_text())["episodes"]} for f in contrast)
        keys = [k for k in keys if first[k] == 1.0 and second[k] == 0.0]
        print(json.dumps({"contrast_pool": len(keys)}), flush=True)
    return random.Random(seed).sample(keys, count)


def scene_name(scene_id):
    parts = Path(scene_id).parts
    return parts[-3] if len(parts) >= 3 else parts[0]


def loudness(observations):
    wave = observations.get("audiogoal")
    if wave is None:
        return None
    wave = np.asarray(wave, dtype=np.float32)
    return [float(np.sqrt(np.mean(wave[c] ** 2))) for c in range(min(2, wave.shape[0]))]


@torch.no_grad()
def rollout(run_dir, keys, args, out_dir):
    variant = run_dir.name.rsplit("-", 1)[0]
    checkpoint = run_dir / "best.pth"
    config = replica_config(
        out_dir / "env", args.cache, "test_paired_unheard", split_path=args.split_path, seed=args.seed, workers=1,
        waveform=waveform_mode(variant), spatial_map=extras(variant).get("spatial_map", False),
        dataset=extras(variant).get("dataset", "replica"),
        waypoints=extras(variant).get("waypoints", 0),
    )
    device = torch.device("cuda:0")
    precision, _, cache = run_options(checkpoint)
    dataset = make_dataset(config.TASK_CONFIG.DATASET.TYPE, config=config.TASK_CONFIG.DATASET)
    full = {(scene_name(e.scene_id), str(e.episode_id)): (e.scene_id, str(e.episode_id))
            for e in dataset.episodes}
    features = features_for(variant, device, precision, cache_vision=cache)
    policy = None
    for key in keys:
        target = out_dir / f"{key[0]}-{key[1]}.pkl"
        if target.exists():
            continue
        configure_runtime(args.seed)
        env = make_evaluation_worker(config, ("episode", (full[key],)), 0)
        try:
            if policy is None:
                policy = build_policy(_Spaces(env), config, features, variant, device).eval()
                load_policy(policy, checkpoint)
            observations = env.reset()
            episode = env.habitat_env.current_episode
            assert (scene_name(episode.scene_id), str(episode.episode_id)) == key
            sim = env.habitat_env.sim
            state, previous, masks = initial_state(policy, 1, device)
            steps = []

            def record(obs):
                agent = sim.get_agent_state()
                q = agent.rotation
                steps.append({"rgb": np.asarray(obs["rgb"], dtype=np.uint8).copy(),
                              "position": np.asarray(agent.position, dtype=np.float32).copy(),
                              "rotation": [float(q.w), float(q.x), float(q.y), float(q.z)],
                              "loudness": loudness(obs)})

            while True:
                record(observations)
                _, action, state = choose_actions(policy, features([observations]), state, previous,
                                                  masks, True, 1.0)
                pick = int(action.item())
                steps[-1]["action"] = pick
                observations, _, done, info = env.step(action=pick)
                previous = action
                masks = torch.ones_like(masks)
                if done:
                    record(observations)
                    break
            graph = np.stack([n["point"] for _, n in sim.graph.nodes(data=True)]).astype(np.float32)
            data = {"key": key, "variant": variant, "checkpoint": str(checkpoint),
                    "sound": episode.info["sound"], "goal": np.asarray(episode.goals[0].position),
                    "start": np.asarray(episode.start_position), "graph": graph, "steps": steps,
                    "success": float(info["success"]), "spl": float(info["spl"]),
                    "distance_to_goal": float(info["distance_to_goal"])}
            temporary = target.with_suffix(".part")
            with open(temporary, "wb") as f:
                pickle.dump(data, f)
            temporary.rename(target)
            print(json.dumps({"policy": out_dir.name, "key": key, "steps": len(steps) - 1,
                              "success": data["success"], "spl": round(data["spl"], 3)}), flush=True)
        finally:
            env.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["rollout"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--split-path", type=Path, required=True)
    ap.add_argument("--policy", action="append", required=True, help="name=run_dir")
    ap.add_argument("--count", type=int, default=8)
    ap.add_argument("--pick-seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--contrast", nargs=2, type=Path, metavar=("FIRST_METRICS", "SECOND_METRICS"))
    args = ap.parse_args()
    keys = pick_episodes(args.split_path, args.count, args.pick_seed, args.contrast)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "episodes.json").write_text(json.dumps(keys, indent=1) + "\n")
    for spec in args.policy:
        name, run = spec.split("=", 1)
        target = args.out / name
        target.mkdir(exist_ok=True)
        rollout(Path(run), keys, args, target)


if __name__ == "__main__":
    main()
