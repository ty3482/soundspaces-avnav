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

With --planner NAME OPTIONS_JSON (2026-12-09) the policy NAME acts as the localise-then-plan agent of
study.evaluate --planner belief, with the same options as its formal test, e.g.
'{"handover": 0.5, "stop_gate": 0.5, "decay": 0.85, "obstacle_radius": 0.3, "robust": true,
  "aux_members": ["RUN_DIR_202/best.pth", "RUN_DIR_303/best.pth"]}'.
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
import study.evaluate as E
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


def _internals(env, observations, batch, rec, policy_pick, planned):
    """--internals (2026-12-10, explainer page): per-step inputs and intermediate quantities of the
    localise-then-plan agent. Read-only: nothing here feeds back into the agent."""
    out = {"policy_pick": int(policy_pick), "by_planner": bool(planned),
           "depth": np.round(np.asarray(observations["depth"], dtype=np.float32)[..., 0] * 255).astype(np.uint8),
           "map": np.asarray(observations["spatial_map"], dtype=np.float16),
           "pointgoal_true": [float(v) for v in observations["pointgoal_with_gps_compass"]],
           "pose": env.planner_pose(),
           "aux": [E.AUX_PRED[0][0].tolist()] + [m[0].tolist() for m in (E.AUX_PRED[1] or [])],
           "logits": E.LOGITS[-1][0].tolist() if E.LOGITS else None}
    try:
        out["cues"] = batch["binaural_features"][0].float().cpu().numpy().astype(np.float32)
    except (KeyError, TypeError, IndexError):
        out["cues"] = None
    wave = observations.get("audiogoal")
    if wave is not None:  # 2 x 512 peak envelope of the 1 s two-ear waveform, for display
        w = np.asarray(wave, dtype=np.float32)
        n = w.shape[1] // 512 * 512
        out["wave"] = np.abs(w[:, :n]).reshape(2, 512, -1).max(-1).astype(np.float16)
        out["wave_rms"] = [float(np.sqrt(np.mean(w[c] ** 2))) for c in range(2)]
    belief = rec["belief"]
    lp = belief.posterior_log()
    out["belief"] = np.clip(lp - lp.max(), -80.0, 0.0).astype(np.float16)
    out["estimate"] = list(belief.estimate())
    out["belief_updates"] = int(belief.updates)
    out["obstacle"] = sorted(env._obstacle)
    out["free"] = sorted(env._free)
    out["visited"] = sorted({env._cell_of(p) for p in env._points.values()})
    out["bumps"] = sorted(env._blocked_edges())
    out["edges_seen"] = sorted(e for e in env._edges_seen if e not in env._traversed)
    out["path"] = list(getattr(env, "_plan_path", [])) if planned else None
    return out


class _One:
    """VectorEnv.call stand-in for one environment (study.evaluate._planner_override)."""

    def __init__(self, env):
        self.env = env

    def call(self, names, args=None):
        return [getattr(self.env, n)(**((args or [{}])[k])) for k, n in enumerate(names)]


@torch.no_grad()
def rollout(run_dir, keys, args, out_dir, plan=None):
    variant = run_dir.name.rsplit("-", 1)[0]
    checkpoint = run_dir / "best.pth"
    config = replica_config(
        out_dir / "env", args.cache, "test_paired_unheard", split_path=args.split_path, seed=args.seed, workers=1,
        waveform=waveform_mode(variant), spatial_map=extras(variant).get("spatial_map", False),
        dataset=extras(variant).get("dataset", "replica"),
        waypoints=extras(variant).get("waypoints", 0),
    )
    planner = None
    if plan is not None:  # same settings as study.evaluate --planner belief
        config.defrost()
        config.STUDY_PLANNER_DEPTH = True
        config.STUDY_PLANNER_GRAPH = False
        config.STUDY_PLANNER_OBSTACLE_RADIUS = float(plan.get("obstacle_radius", 0.0))
        config.STUDY_PLANNER_OBSTACLE_COST = float(plan.get("obstacle_cost", 8.0))
        config.STUDY_PLANNER_EDGE_COST = float(plan.get("edge_cost", 0.0))
        config.TASK_CONFIG.TASK.SENSORS = [*config.TASK_CONFIG.TASK.SENSORS, "POINTGOAL_WITH_GPS_COMPASS_SENSOR"]
        config.TASK_CONFIG.TASK.POINTGOAL_WITH_GPS_COMPASS_SENSOR.GOAL_FORMAT = "POLAR"
        config.TASK_CONFIG.TASK.POINTGOAL_WITH_GPS_COMPASS_SENSOR.DIMENSIONALITY = 2
        config.freeze()
        planner = {"mode": "belief", "handover": float(plan.get("handover", 3.0)), "kappa": 3.0, "sigma": 0.5,
                   "engage_after": int(plan.get("engage_after", 0)), "decay": float(plan.get("decay", 1.0)),
                   "min_conf": 0.0, "calibrated": False, "robust": bool(plan.get("robust", False))}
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
                if plan is not None and plan.get("aux_members"):
                    extra = []
                    for path in plan["aux_members"]:
                        member = build_policy(_Spaces(env), config, features, variant, device).eval()
                        load_policy(member, Path(path))
                        extra.append(member)
                    policy = E.AuxBundle(policy, extra).eval()
            # module globals of study.evaluate used by choose_actions / _planner_override
            E.AUX_PRED = [None, None] if planner is not None else None
            E.STOP_GATE = ({"tau": float(plan["stop_gate"]), "source": "aux", "gated_steps": 0}
                           if plan is not None and plan.get("stop_gate") is not None else None)
            plans = [E._plan_record()]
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

            internals = bool(getattr(args, "internals", False)) and planner is not None
            while True:
                record(observations)
                batch = features([observations])
                if internals:
                    E.LOGITS = []
                _, action, state = choose_actions(policy, batch, state, previous, masks, True, 1.0)
                pick = int(action.item())
                if planner is not None:
                    policy_pick, before = pick, plans[0]["planner_steps"]
                    pick = E._planner_override(_One(env), planner, plans, [observations], [pick])[0]
                    action = torch.tensor([[pick]], dtype=torch.long, device=device)
                    if internals:  # explainer page: everything the agent computed at this step
                        steps[-1]["internals"] = _internals(env, observations, batch, plans[0], policy_pick,
                                                            plans[0]["planner_steps"] > before)
                steps[-1]["action"] = pick
                observations, _, done, info = env.step(action=pick)
                previous = action
                masks = torch.ones_like(masks)
                if done:
                    record(observations)
                    break
            graph = np.stack([n["point"] for _, n in sim.graph.nodes(data=True)]).astype(np.float32)
            data = {"key": key, "variant": variant, "checkpoint": str(checkpoint), "planner": plan,
                    "planner_steps": plans[0]["planner_steps"],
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
    ap.add_argument("--planner", nargs=2, metavar=("NAME", "OPTIONS_JSON"),
                    help="run policy NAME as the localise-then-plan agent with these evaluate options")
    ap.add_argument("--keys", nargs="+", metavar="SCENE:EPISODE", help="these episodes instead of a random pick")
    ap.add_argument("--internals", action="store_true",
                    help="with --planner: also store per-step inputs, goal-head outputs, belief grid, map and plan")
    args = ap.parse_args()
    if args.keys:
        keys = [tuple(k.split(":", 1)) for k in args.keys]
    else:
        keys = pick_episodes(args.split_path, args.count, args.pick_seed, args.contrast)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "episodes.json").write_text(json.dumps(keys, indent=1) + "\n")
    for spec in args.policy:
        name, run = spec.split("=", 1)
        target = args.out / name
        target.mkdir(exist_ok=True)
        plan = json.loads(args.planner[1]) if args.planner and args.planner[0] == name else None
        rollout(Path(run), keys, args, target, plan)


if __name__ == "__main__":
    main()
