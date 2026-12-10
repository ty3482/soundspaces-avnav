"""Evaluate the matched Replica policies and the released depth checkpoint."""

import argparse
import hashlib
import json
import math
import os
import random
import time
import zlib
from pathlib import Path

import numpy as np
import torch
from habitat import VectorEnv
from habitat.datasets import make_dataset

from study.configuration import SCHEMES, extras, replica_config, waveform_mode
from study.features import FrozenFeatures, features_for
from study.policy import make_policy, recurrent_shape
from study.worker import make_evaluation_worker


def configure_runtime(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.enable_cudnn_sdp(False)


class Ensemble(torch.nn.Module):
    """Policies of independently trained seeds of one variant acting as one agent.

    Each member keeps its own recurrent state (stacked along the layer axis) and sees the
    same observations and previous action. The ensemble's action distribution is the
    normalised mean of the members' log-probabilities (a geometric mean of the members'
    policies): where members agree it equals each member's policy, where they disagree it
    is flatter, so it does not sharpen the policy the way a lower temperature does. The
    value is the members' mean value (only used for the value-error diagnostic).
    """

    def __init__(self, members):
        super().__init__()
        self.members = torch.nn.ModuleList(members)
        shapes = {recurrent_shape(m) for m in members}
        if len(shapes) != 1:
            raise ValueError(f"ensemble members differ in recurrent shape: {shapes}")
        self.member_layers, self.width = shapes.pop()

    def step(self, observations, state, previous, masks):
        values, logprobs, states = [], [], []
        for k, member in enumerate(self.members):
            part = state[k * self.member_layers:(k + 1) * self.member_layers]
            hidden, part = member.net(observations, part, previous, masks)
            logprobs.append(member.action_distribution(hidden).logits)  # normalised log-probs
            values.append(member.critic(hidden))
            states.append(part)
        mean = torch.stack(logprobs).mean(0)
        return torch.stack(values).mean(0), mean - torch.logsumexp(mean, -1, keepdim=True), torch.cat(states)


class AuxBundle(torch.nn.Module):
    """--aux-members (2026-12-09): one acting policy plus extra checkpoints of the same variant used
    only for their aux goal heads (localisation ensemble for the belief). Every model keeps its own
    recurrent state (stacked along the layer axis, acting policy first) and sees the same observations,
    previous action and masks; actions, value and the stop gate come from the acting policy alone."""

    def __init__(self, main, extra, scales=None):
        super().__init__()
        self.main, self.extra = main, torch.nn.ModuleList(extra)
        # per extra member distance scale (None = the global --aux-distance-scale); --aux-hetero sets it
        self.scales = list(scales) if scales is not None else [None] * len(extra)
        shapes = {recurrent_shape(m) for m in [main, *extra]}
        if len(shapes) != 1:
            raise ValueError(f"aux members differ in recurrent shape: {shapes}")
        self.member_layers, self.width = shapes.pop()

    def __len__(self):
        return 1 + len(self.extra)


def initial_state(policy, num_envs, device):
    if isinstance(policy, Ensemble):
        layers, width = policy.member_layers * len(policy.members), policy.width
    elif isinstance(policy, AuxBundle):
        layers, width = policy.member_layers * len(policy), policy.width
    else:
        layers, width = recurrent_shape(policy)
    state = torch.zeros(layers, num_envs, width, device=device)
    actions = torch.zeros(num_envs, 1, dtype=torch.long, device=device)
    masks = torch.zeros(num_envs, 1, device=device)
    return state, actions, masks


def build_policy(envs, config, features, scheme, device):
    vision, audio, memory, _ = SCHEMES[scheme]
    observation_space = features.observation_space(envs.observation_spaces[0])
    return make_policy(
        observation_space,
        envs.action_spaces[0],
        config.RL.PPO.hidden_size,
        vision=vision,
        audio=audio,
        memory=memory,
        options=extras(scheme),
    ).to(device)


def write_json(path, data):
    temporary = path.with_suffix(f".{os.getpid()}.part")
    temporary.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    os.replace(temporary, path)


def episode_key(episode):
    return episode.scene_id, str(episode.episode_id)


def evaluation_envs(config, sharding="scene", scenes=None):
    # The release stores validation and test episodes in a single file.
    # The upstream launcher only shards splits with per-scene content files.
    # "scene" (formal runs) gives each worker whole scenes; "episode" deals episodes
    # round-robin so an unbalanced split (646 of 1000 test episodes in one scene) is
    # spread evenly. Metrics are per episode, so both give the same greedy results.
    dataset = make_dataset(config.TASK_CONFIG.DATASET.TYPE, config=config.TASK_CONFIG.DATASET)
    if scenes:  # smoke only: restrict to these scene names (any path component of scene_id;
        # loaded scene ids carry the SCENES_DIR prefix)
        dataset.episodes = [e for e in dataset.episodes if set(e.scene_id.split("/")) & set(scenes)]
    if sharding == "scene":
        scenes = sorted({episode.scene_id for episode in dataset.episodes})
        count = min(config.NUM_PROCESSES, len(scenes))
        groups = [("scene", tuple(scenes[i::count])) for i in range(count)]
    elif sharding == "episode":
        keys = sorted(episode_key(episode) for episode in dataset.episodes)
        count = min(config.NUM_PROCESSES, len(keys))
        groups = [("episode", tuple(keys[i::count])) for i in range(count)]
    else:
        raise ValueError(sharding)
    if count == 0:
        raise ValueError("Empty Replica split")
    return VectorEnv(
        make_env_fn=make_evaluation_worker,
        env_fn_args=tuple((config, groups[i], i) for i in range(count)),
        auto_reset_done=True,
    )


def run_options(checkpoint):
    """Evaluation options recorded in the run's recipe (absent for the formal runs)."""
    recipe = Path(checkpoint).parent / "recipe.json"
    data = json.loads(recipe.read_text()) if recipe.is_file() else {}
    return (data.get("encoder_precision", "float32"), data.get("eval_sharding", "scene"),
            data.get("feature_cache", False))


def sum_value_error(transitions, gamma):
    value_error = 0.0
    returns = 0.0
    for value, reward in reversed(transitions):
        returns = reward + gamma * returns
        value_error += (value - returns) ** 2
    return value_error


LOGITS = None  # --save-logits: list of per-step logits tensors (diagnostic only)
AUX_PRED = None  # --aux-diag: the aux goal head's output of the latest decision (diagnostic only)
# --aux-distance-scale k (2026-12-09): heard (telephone) task, models trained on other sounds. The
# aux head reads distance partly from loudness, and on the telephone it predicts about half the true
# distance (Replica test median 0.52 vs 0.80 on unheard sounds), so the agent stops early. In the heard
# setting the sound is known, so k is fitted on its validation split (median true / predicted distance)
# and every aux distance (acting head and --aux-members) becomes log1p(k * max(expm1(l_hat), 0)) before
# the belief and the STOP gate read it. 1.0 = unchanged.
AUX_DIST_SCALE = 1.0
ROBUST_TABLE = None  # --belief-robust-table: {"path", "sha256"} of the study.robust_fit table in use


def _scale_aux(aux, k=None):
    k = AUX_DIST_SCALE if k is None else k
    if k == 1.0:
        return aux
    aux = aux.clone()
    aux[:, 0] = torch.log1p(k * torch.clamp(torch.expm1(aux[:, 0]), min=0.0))
    return aux


def feature_key(variant):
    """Everything features_for / the environment config read from a variant: two variants with equal keys
    see identical frozen features and observations (used to admit --aux-hetero members)."""
    ex = extras(variant)
    vision, audio, _, _ = SCHEMES[variant]
    keys = ("loudness", "vision_mode", "vision_res", "audio_mode", "audio_backbone", "vision_backbone",
            "audio_binaural", "binaural_groups", "binaural_level", "audio_learned", "spatial_map", "waypoints")
    return (vision, audio, ex.get("dataset", "replica"),
            tuple((k, json.dumps(ex.get(k), sort_keys=True)) for k in keys))


def audio_inputs_cover(main, member):
    """The environment built for variant main also provides every audio input variant member reads
    ('both' = spectrogram and waveform)."""
    have, need = waveform_mode(main), waveform_mode(member)
    return need == have or (have == "both" and need in (True, False))
# --stop-gate (2026-12-09): STOP (action 0) is removed from the sampling distribution while the source
# distance estimate exceeds tau; source "aux" = expm1 of the aux head's log1p-distance output, "true" =
# the privileged pointgoal distance (ceiling only). STOP_GATE["true_distance"] is set per decision.
STOP_GATE = None


def choose_actions(policy, observations, state, previous, masks, sample, temperature):
    """Greedy (mode), sampled, or temperature-scaled sampled actions.

    temperature=None keeps the upstream behaviour (Policy.act). Otherwise actions are drawn
    from softmax(logits / temperature): 1 matches ordinary sampling in distribution, values
    towards 0 approach the greedy policy while keeping some randomness to escape loops.
    """
    if isinstance(policy, Ensemble):
        if temperature is None:
            raise ValueError("an ensemble needs --temperature (1.0 = the upstream sampled protocol)")
        values, logits, state = policy.step(observations, state, previous, masks)
        return values, torch.multinomial(torch.softmax(logits / temperature, dim=-1), 1), state
    if temperature is None:
        values, actions, _, state = policy.act(
            observations, state, previous, masks, deterministic=not sample)
        return values, actions, state
    bundle = policy if isinstance(policy, AuxBundle) else None
    if bundle is not None:
        n = bundle.member_layers
        member_aux, parts = [], [None]
        for k, extra in enumerate(bundle.extra, start=1):
            h_k, part = extra.net(observations, state[k * n:(k + 1) * n], previous, masks)
            member_aux.append(_scale_aux(extra.aux_goal_head(h_k).detach().float().cpu(), bundle.scales[k - 1]))
            parts.append(part)
        policy = bundle.main
        hidden, parts[0] = policy.net(observations, state[:n], previous, masks)
        state = torch.cat(parts)
    else:
        hidden, state = policy.net(observations, state, previous, masks)
    logits = policy.action_distribution(hidden).logits
    aux = _scale_aux(policy.aux_goal_head(hidden).detach().float()) if (AUX_PRED is not None or
                                                             (STOP_GATE and STOP_GATE["source"] == "aux")) else None
    if AUX_PRED is not None:
        AUX_PRED[0] = aux.cpu()
        AUX_PRED[1] = member_aux if bundle is not None else None
    if LOGITS is not None:
        # raw head output (Categorical.logits is normalised, which hides the logit scale)
        head = getattr(policy.action_distribution, "linear", None)
        LOGITS.append((head(hidden) if head is not None else logits).detach().float().cpu())
    probabilities = torch.softmax(logits / temperature, dim=-1)
    if STOP_GATE:
        if STOP_GATE["source"] == "aux":
            distance = torch.expm1(aux[:, 0])
        else:
            distance = torch.tensor(STOP_GATE["true_distance"], device=probabilities.device)
        gated = distance > STOP_GATE["tau"]
        probabilities = probabilities.clone()
        probabilities[gated, 0] = 0.0
        probabilities = probabilities / probabilities.sum(dim=-1, keepdim=True)
        STOP_GATE["gated_steps"] += int(gated.sum())
    return policy.critic(hidden), torch.multinomial(probabilities, 1), state


@torch.no_grad()
def evaluate(envs, policy, features, device, limit=None, sample=False, seed=2027, gamma=0.99,
             temperature=None, trace=False, oracle=False, planner=None):
    started = time.monotonic()
    episode_total = sum(envs.count_episodes())
    if limit is not None:
        episode_total = min(episode_total, limit)
    if episode_total <= 0:
        raise ValueError("Empty evaluation split")
    observations = envs.reset()
    current = envs.current_episodes()
    if policy is not None:
        state, previous, masks = initial_state(policy, len(current), device)
    generator = random.Random(seed)
    actions_per_environment = envs.action_spaces[0].n
    result = {}
    histories = [[] for _ in current]
    cells = [[] for _ in current]  # with trace: agent (x, z) before every action
    auxes = [[] for _ in current]  # with --aux-diag: per step [pred(3), true (distance, bearing)]
    plans = [_plan_record() for _ in current]  # with --planner: per-episode controller state
    while len(result) < episode_total:
        if trace:
            for i, cell in enumerate(envs.call(["agent_cell"] * len(current))):
                cells[i].append(cell)
        if STOP_GATE and STOP_GATE["source"] == "true":
            STOP_GATE["true_distance"] = [float(o["pointgoal_with_gps_compass"][0]) for o in observations]
        if policy is not None:
            values, actions, state = choose_actions(
                policy, features(observations), state, previous, masks, sample, temperature
            )
            picks = actions.flatten().tolist()
            estimates = values.flatten().tolist()
        elif oracle:  # diagnostic: privileged waypoint choice (study.waypoints.oracle_waypoint)
            picks = [int(a) for a in envs.call(["oracle_waypoint"] * len(current))]
            estimates = [0.0] * len(picks)
        else:
            picks = [generator.randrange(actions_per_environment) for _ in current]
            estimates = [0.0] * len(picks)
        if planner is not None:
            picks = _planner_override(envs, planner, plans, observations, picks)
            actions = torch.tensor(picks, dtype=torch.long, device=device).view(-1, 1)
        if AUX_PRED is not None:  # diagnostic: (head output, true polar goal) before this action
            truth = [o["pointgoal_with_gps_compass"] for o in observations]
            for i in range(len(current)):
                row = [*map(float, AUX_PRED[0][i]), *map(float, truth[i])]
                for member in (AUX_PRED[1] or []):  # --aux-members: extra heads' predictions appended
                    row.extend(map(float, member[i]))
                auxes[i].append(row)
        observations, rewards, finished, infos = map(list, zip(*envs.step(picks)))
        next_episodes = envs.current_episodes() if any(finished) else current
        keep = []
        for i, (episode, reward, done, info) in enumerate(zip(current, rewards, finished, infos)):
            histories[i].append((estimates[i], float(reward)))
            if done:
                key = episode_key(episode)
                if key not in result and len(result) < episode_total:
                    metrics = {name: float(info[name])
                               for name in ("success", "spl", "sna", "distance_to_goal")}
                    if not all(math.isfinite(x) for x in metrics.values()):
                        raise ValueError(f"Non-finite evaluation metric for {key}: {metrics}")
                    result[key] = {
                        "scene": Path(episode.scene_id).parts[-3],
                        "episode": str(episode.episode_id),
                        "sound": episode.info["sound"],
                        **metrics,
                        "steps": len(histories[i]),
                        "reward": sum(reward_i for _, reward_i in histories[i]),
                        "value_squared_error": sum_value_error(histories[i], gamma),
                    }
                    if trace:
                        result[key]["cells"] = cells[i]
                    if AUX_PRED is not None:
                        result[key]["aux"] = auxes[i]
                    if planner is not None:
                        result[key]["planner"] = _plan_summary(plans[i])
                histories[i] = []
                cells[i] = []
                auxes[i] = []
                plans[i] = _plan_record()
            if episode_key(next_episodes[i]) not in result:
                keep.append(i)
        if len(result) == episode_total:
            break
        for i in reversed(range(len(current))):
            if i not in keep:
                envs.pause_at(i)
        if not keep:
            raise RuntimeError(f"Only evaluated {len(result)} of {episode_total} episodes")
        observations = [observations[i] for i in keep]
        current = [next_episodes[i] for i in keep]
        histories = [histories[i] for i in keep]
        cells = [cells[i] for i in keep]
        auxes = [auxes[i] for i in keep]
        plans = [plans[i] for i in keep]
        if policy is not None:
            state = state[:, keep]
            previous = actions[keep]
            masks = torch.tensor([[not finished[i]] for i in keep], dtype=torch.float32, device=device)
    rows = [result[key] for key in sorted(result)]
    summary = {key: sum(row[key] for row in rows) / len(rows)
               for key in ("success", "spl", "sna", "distance_to_goal", "reward")}
    summary["episodes"] = len(rows)
    if policy is not None:
        summary["value_mse"] = sum(row["value_squared_error"] for row in rows) / sum(
            row["steps"] for row in rows
        )
    return {"summary": summary, "episodes": rows, "evaluation_seconds": time.monotonic() - started}


def _plan_record():
    return {"belief": None, "planner_steps": 0, "steps": 0, "recon": [], "est_err": []}


def _plan_summary(rec):
    out = {"planner_steps": rec["planner_steps"], "steps": rec["steps"]}
    if rec.get("sim_steps"):
        out["far_path_sim_steps"] = rec["sim_steps"]
    if rec["recon"]:
        out["recon_err_max_m"] = max(rec["recon"])
    if rec["est_err"]:
        out["est_err_m"] = rec["est_err"]  # belief: |estimate - source| at every step
    if rec.get("lev"):
        out["level_trace"] = rec["lev"]  # per step [x, z, level dB, true Euclidean distance, heading deg]
    if rec.get("pathwp"):
        out["path_waypoints"] = rec["pathwp"]  # per step [x2, z2, x4, z4] (privileged diagnostic)
    if rec.get("lscore"):
        out["level_scores"] = rec["lscore"]  # per step, log p(true cell) at each --level-score sigma
    if rec.get("target_err"):
        out["target_err_m"] = rec["target_err"]  # --belief-target median: |target - source| per step
    if rec["belief"] is not None:
        out["belief_updates"] = rec["belief"].updates
        out["confidence"] = rec.get("conf", [])
    return out


def _planner_override(envs, planner, plans, observations, picks):
    """study.localise: replace the policy's action by the map planner's step towards the goal
    estimate while the estimate is at least planner["handover"] metres away."""
    from study.localise import BeliefGrid, goal_world

    poses = envs.call(["planner_pose"] * len(picks))
    paths = envs.call(["path_waypoint"] * len(picks)) if planner.get("far_path_sim") is not None else None
    if planner.get("log_path"):  # PRIVILEGED diagnostic: true shortest-path points 2 m and 4 m ahead, per step
        p2 = envs.call(["path_waypoint"] * len(picks), [{"ahead_m": 2.0}] * len(picks))
        p4 = envs.call(["path_waypoint"] * len(picks), [{"ahead_m": 4.0}] * len(picks))
        for i in range(len(picks)):
            plans[i].setdefault("pathwp", []).append([round(v, 3) for v in (*p2[i], *p4[i])])
    targets = []
    for i, pose in enumerate(poses):
        rec = plans[i]
        rec["steps"] += 1
        x, z, h = pose["x"], pose["z"], pose["heading"]
        gx, gz = pose["goal"]
        rho, phi = (float(v) for v in observations[i]["pointgoal_with_gps_compass"])
        rx, rz = goal_world(x, z, h, rho, phi)  # convention check against the privileged source
        rec["recon"].append(math.hypot(rx - gx, rz - gz))
        rec.setdefault("lev", []).append([round(x, 3), round(z, 3), round(pose["level"], 2),
                                          round(math.hypot(x - gx, z - gz), 3), int(h)])  # diagnostics only
        if planner["mode"] == "true":
            target = (gx, gz)
        else:
            if rec["belief"] is None:
                rec["belief"] = BeliefGrid(pose["origin"], pose["cell"], planner["kappa"], planner["sigma"],
                                           planner["decay"], planner["calibrated"],
                                           planner.get("robust", False))
                if planner.get("prior"):
                    rec["belief"].set_prior(planner["prior"]["edges"], planner["prior"]["log_area_density"])
                if planner.get("level_model"):
                    alpha, sigma = planner["level_model"]
                    rec["belief"].set_level_model(planner.get("level_alphas") or alpha, sigma)
                    if planner.get("level_a_prior"):
                        rec["belief"].set_level_a_prior(*planner["level_a_prior"])
            preds = [AUX_PRED[0][i].tolist()] + [m[i].tolist() for m in (AUX_PRED[1] or [])]
            rec["belief"].update(x, z, h, preds if len(preds) > 1 else preds[0])
            rec["belief"].add_level(x, z, pose["level"])
            if planner.get("level_score"):  # diagnostic: log score of the true cell per sigma
                rec.setdefault("lscore", []).append(rec["belief"].log_scores(gx, gz, planner["level_score"]))
            if planner.get("target", "map") == "median":
                target = rec["belief"].estimate_median(temper=planner.get("temper", 1.0))
            else:
                target = rec["belief"].estimate()
            conf = rec["belief"].confidence()
            rec.setdefault("conf", []).append(round(conf, 3))
            if planner["min_conf"] > 0 and conf < planner["min_conf"]:
                target = None  # not localised yet: the policy acts
            est = rec["belief"].estimate()
            rec["est_err"].append(round(math.hypot(est[0] - gx, est[1] - gz), 2))
            if planner.get("target", "map") == "median":
                rec.setdefault("target_err", []).append(round(math.hypot(target[0] - gx, target[1] - gz), 2))
        sim_far = planner.get("far_path_sim")
        if sim_far is not None and target is not None and math.hypot(target[0] - x, target[1] - z) > 6.0:
            # PRIVILEGED diagnostic (--far-path-sim NOISE_DEG): while the belief target is > 6 m away, steer to the
            # point 4 m along the true shortest path, its bearing perturbed by N(0, NOISE_DEG) (seeded per episode/step)
            wx, wz = paths[i]
            ang = math.atan2(wz - z, wx - x)
            key = zlib.crc32(f"{rec.get('key', i)}|{rec['steps']}".encode())
            ang += math.radians(sim_far) * float(np.random.default_rng(key).standard_normal())
            r = math.hypot(wx - x, wz - z)
            target = (x + r * math.cos(ang), z + r * math.sin(ang))
            rec["sim_steps"] = rec.get("sim_steps", 0) + 1
        far = (target is not None and math.hypot(target[0] - x, target[1] - z) >= planner["handover"]
               and rec["steps"] > planner["engage_after"])
        if far and planner.get("max_dist", 0) > 0 and math.hypot(target[0] - x, target[1] - z) > planner["max_dist"]:
            far = False  # --planner-max-dist: beyond it the aux bearing is unreliable; the policy acts
        targets.append({"target": list(target)} if far else None)
    need = [i for i, t in enumerate(targets) if t is not None]
    if not need:
        return picks
    steps = [-1] * len(picks)
    # VectorEnv.call runs every environment; ones not handed to the planner get target=None (-1)
    for i, a in enumerate(envs.call(["planner_action"] * len(picks),
                                    [targets[i] or {"target": None} for i in range(len(picks))])):
        steps[i] = int(a)
    out = list(picks)
    for i in need:
        if steps[i] >= 0:
            out[i] = steps[i]
            plans[i]["planner_steps"] += 1
    return out


def load_policy(policy, checkpoint, official=False):
    # Official v0.1.2 weights also contain a pickled YACS config.
    payload = torch.load(checkpoint, map_location="cpu", weights_only=not official)
    weights = payload["state_dict"]
    if official:
        prefix = "actor_critic."
        if not all(key.startswith(prefix) for key in weights):
            raise RuntimeError(f"Unexpected keys in official checkpoint {checkpoint}")
        weights = {key[len(prefix):]: tensor for key, tensor in weights.items()}
    policy.load_state_dict(weights, strict=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, nargs="+",
                        help="one checkpoint, or several of the same variant (seed ensemble, see Ensemble)")
    parser.add_argument("--variant", choices=[*SCHEMES, "official", "random"], default="baseline")
    parser.add_argument("--split", default="test_telephone")
    parser.add_argument("--split-path", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--render-live", action="store_true")
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--oracle-waypoints", action="store_true",
                        help="diagnostic: no policy; privileged waypoint choice (upper bound of "
                             "the waypoint executor); needs a waypoint variant")
    parser.add_argument("--temperature", type=float,
                        help="sample actions from softmax(logits / T); implies sampling")
    parser.add_argument("--eval-sharding", choices=("scene", "episode"),
                        help="override the run recipe's sharding")
    parser.add_argument("--save-logits", type=Path,
                        help="diagnostic: save every decision's logits (needs --temperature) to this .pt")
    parser.add_argument("--trace", action="store_true",
                        help="also record the agent position before every action (diagnostics)")
    parser.add_argument("--aux-diag", action="store_true",
                        help="diagnostic: record the aux goal head's prediction and the true polar goal "
                             "at every step (adds the pointgoal sensor to the eval envs; the policy "
                             "does not read it; needs --temperature and an aux_goal variant)")
    parser.add_argument("--planner", choices=("true", "belief"),
                        help="study.localise: map planner towards the source (true: privileged "
                             "ceiling; belief: aux-head bearing/distance posterior) beyond --handover, "
                             "the policy inside it; needs a spatial-map variant and --temperature")
    parser.add_argument("--handover", type=float, default=3.0, help="metres (study.localise)")
    parser.add_argument("--planner-graph", action="store_true",
                        help="privileged ceiling: plan on the simulator's navigation graph, not the own map")
    parser.add_argument("--obstacle-radius", type=float, default=0.0,
                        help="depth obstacle marks a cell only within this fraction of a cell of its centre")
    parser.add_argument("--obstacle-cost", type=float, default=8.0)
    parser.add_argument("--edge-cost", type=float, default=0.0,
                        help="map planner: extra cost of crossing an edge that depth saw blocked (0 = off)")
    parser.add_argument("--edge-strong", type=float, nargs=2, metavar=("N", "COST"),
                        help="with --edge-cost: edges with >= N obstacle points in one frame cost COST instead")
    parser.add_argument("--stop-gate", type=float,
                        help="remove STOP while the source distance estimate exceeds this many metres")
    parser.add_argument("--stop-gate-source", choices=("aux", "true"), default="aux",
                        help="aux: the aux head's distance; true: privileged distance (ceiling only)")
    parser.add_argument("--depth-stride", type=int, default=4,
                        help="map planner: use every k-th depth pixel in each direction (default 4)")
    parser.add_argument("--unknown-cost", type=float, default=1.5,
                        help="map planner: cost of entering a cell depth never saw (free/visited 1, obstacle --obstacle-cost)")
    parser.add_argument("--scan-radius", type=int, default=0,
                        help="map planner: turn in place to see all four headings before a path through unseen "
                             "cells, unless a scanned cell is within Manhattan distance < R cells (0 = off)")
    parser.add_argument("--level-model", nargs=2, type=float, metavar=("ALPHA", "SIGMA_DB"),
                        help="belief planner: add level evidence (study.localise.BeliefGrid.set_level_model)")
    parser.add_argument("--belief-prior", type=Path,
                        help="belief: source-location prior JSON {edges, log_area_density} by distance from the start")
    parser.add_argument("--log-path", action="store_true",
                        help="PRIVILEGED diagnostic: record the true shortest-path points 2 m and 4 m ahead per step")
    parser.add_argument("--far-path-sim", type=float,
                        help="PRIVILEGED diagnostic: beyond 6 m steer to the true path point 4 m ahead with N(0, deg) bearing noise")
    parser.add_argument("--level-score", nargs="+", type=float,
                        help="diagnostic: record log p(true source cell) per step for these level sigmas (0 = none)")
    parser.add_argument("--level-a-prior", nargs=2, type=float, metavar=("MU_DB", "TAU_DB"),
                        help="with --level-model: Gaussian prior on the episode source level (default: flat, profiled out)")
    parser.add_argument("--level-alphas", nargs="+", type=float,
                        help="with --level-model: profile the attenuation slope over these values (ALPHA then unused)")
    parser.add_argument("--planner-max-dist", type=float, default=0.0,
                        help="planner acts only while its target is within this many metres (0 = no limit)")
    parser.add_argument("--belief-target", choices=("map", "median"), default="map",
                        help="planner target: belief maximum (map) or the cell minimising expected distance (median)")
    parser.add_argument("--belief-temper", type=float, default=1.0,
                        help="with --belief-target median: posterior softmax(logp / temper)")
    parser.add_argument("--engage-after", type=int, default=0,
                        help="planner may act only after this many steps of the episode (study.localise)")
    parser.add_argument("--belief-decay", type=float, default=1.0)
    parser.add_argument("--aux-members", nargs="+", type=Path,
                        help="extra checkpoints of the same variant whose aux heads are added to the belief")
    parser.add_argument("--aux-hetero", nargs="+", action="append", metavar="ARG",
                        help="VARIANT K CHECKPOINT...: extra aux-head members of another variant with identical "
                             "frozen features (e.g. multi-sound models in the heard task), their distances scaled "
                             "by K instead of --aux-distance-scale; repeatable, appended after --aux-members")
    parser.add_argument("--aux-distance-scale", type=float, default=1.0,
                        help="multiply every aux distance prediction by k (heard sound: k fitted on its validation split)")
    parser.add_argument("--belief-robust", action="store_true",
                        help="heavy-tailed per-step likelihood fitted on Replica val unheard (study.localise.ROBUST_BY_PRED_L)")
    parser.add_argument("--belief-robust-table", type=Path,
                        help="with --belief-robust: per-bin parameters from study.robust_fit (JSON) instead of "
                             "study.localise.ROBUST_BY_PRED_L")
    parser.add_argument("--belief-calibrated", action="store_true",
                        help="distance-dependent kappa and sigma 0.55 (study.localise.KAPPA_BY_PRED_L)")
    parser.add_argument("--belief-confidence", type=float, default=0.0,
                        help="planner acts only while the belief mass within 3 m of its maximum is >= this")
    parser.add_argument("--belief-kappa", type=float, default=3.0)
    parser.add_argument("--belief-sigma", type=float, default=0.5)
    parser.add_argument("--dataset", choices=("replica", "mp3d"),
                        help="dataset for --variant official/random (trained variants carry their own)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    configure_runtime(args.seed)
    official = args.variant == "official"
    variant = "baseline" if official or args.variant == "random" else args.variant
    vision, audio, _, _ = SCHEMES[variant]
    config = replica_config(
        args.out, args.cache, args.split, split_path=args.split_path, seed=args.seed,
        workers=args.workers, waveform=waveform_mode(variant), official_depth=official,
        rendered=not args.render_live, spatial_map=extras(variant).get("spatial_map", False),
        dataset=args.dataset or extras(variant).get("dataset", "replica"),
        waypoints=extras(variant).get("waypoints", 0),
    )
    if args.planner:
        if not extras(variant).get("spatial_map") or args.temperature is None:
            parser.error("--planner needs a spatial-map variant and --temperature")
        if args.planner == "belief" and not extras(variant).get("aux_goal"):
            parser.error("--planner belief needs an aux_goal variant")
        config.defrost()
        config.STUDY_PLANNER_DEPTH = True
        config.STUDY_PLANNER_GRAPH = bool(args.planner_graph)
        config.STUDY_PLANNER_OBSTACLE_RADIUS = args.obstacle_radius
        config.STUDY_PLANNER_OBSTACLE_COST = args.obstacle_cost
        config.STUDY_PLANNER_EDGE_COST = args.edge_cost
        config.STUDY_PLANNER_SCAN_RADIUS = args.scan_radius
        config.STUDY_PLANNER_UNKNOWN_COST = args.unknown_cost
        config.STUDY_PLANNER_DEPTH_STRIDE = args.depth_stride
        if args.edge_strong:
            if not args.edge_cost > 0:
                parser.error("--edge-strong needs --edge-cost")
            config.STUDY_PLANNER_EDGE_STRONG_N = int(args.edge_strong[0])
            config.STUDY_PLANNER_EDGE_STRONG_COST = float(args.edge_strong[1])
        config.freeze()
    if args.stop_gate is not None:
        if args.temperature is None or (args.stop_gate_source == "aux" and not extras(variant).get("aux_goal")):
            parser.error("--stop-gate needs --temperature (and an aux_goal variant for source aux)")
        global STOP_GATE
        STOP_GATE = {"tau": args.stop_gate, "source": args.stop_gate_source, "gated_steps": 0}
    if args.aux_diag or args.planner or (args.stop_gate is not None and args.stop_gate_source == "true"):
        config.defrost()
        config.TASK_CONFIG.TASK.SENSORS = [*config.TASK_CONFIG.TASK.SENSORS, "POINTGOAL_WITH_GPS_COMPASS_SENSOR"]
        config.TASK_CONFIG.TASK.POINTGOAL_WITH_GPS_COMPASS_SENSOR.GOAL_FORMAT = "POLAR"
        config.TASK_CONFIG.TASK.POINTGOAL_WITH_GPS_COMPASS_SENSOR.DIMENSIONALITY = 2
        config.freeze()
    if args.aux_diag or args.planner == "belief":
        if not extras(variant).get("aux_goal") or args.temperature is None:
            parser.error("--aux-diag needs an aux_goal variant and --temperature")
        global AUX_PRED
        AUX_PRED = [None, None]
    if args.aux_distance_scale != 1.0:
        if not extras(variant).get("aux_goal"):
            parser.error("--aux-distance-scale needs an aux_goal variant")
        global AUX_DIST_SCALE
        AUX_DIST_SCALE = float(args.aux_distance_scale)
    if args.belief_robust_table:
        if not args.belief_robust:
            parser.error("--belief-robust-table needs --belief-robust")
        import study.localise as localise
        raw = args.belief_robust_table.read_bytes()
        bins = json.loads(raw)["bins"]
        localise.ROBUST_BY_PRED_L = tuple(
            (float("inf") if i == len(bins) - 1 else float(b["hi"]), float(b["kappa"]), float(b["w"]),
             float(b["sigma"]), float(b["wd"])) for i, b in enumerate(bins))
        global ROBUST_TABLE
        ROBUST_TABLE = {"path": str(args.belief_robust_table), "sha256": hashlib.sha256(raw).hexdigest(),
                        "rows": localise.ROBUST_BY_PRED_L[:-1] + ((None,) + localise.ROBUST_BY_PRED_L[-1][1:],)}
    device = torch.device("cuda:0")
    if args.checkpoint:
        options = {run_options(c) for c in args.checkpoint}
        if len(options) != 1:
            parser.error(f"ensemble members differ in evaluation options: {options}")
        precision, sharding, cache = options.pop()
    else:
        precision, sharding, cache = ("float32", "scene", False)
    if args.eval_sharding:
        sharding = args.eval_sharding
    envs = evaluation_envs(config, sharding)
    try:
        features = features_for(variant, device, precision, cache_vision=cache)
        policy = None
        if args.oracle_waypoints and not extras(variant).get("waypoints"):
            parser.error("--oracle-waypoints needs a waypoint variant")
        if args.variant != "random" and not args.oracle_waypoints:
            if args.checkpoint is None:
                parser.error("--checkpoint is required for trained policies")
            members = []
            for checkpoint in args.checkpoint:
                member = build_policy(envs, config, features, variant, device).eval()
                load_policy(member, checkpoint, official)
                members.append(member)
            policy = members[0] if len(members) == 1 else Ensemble(members).eval()
            if args.aux_members or args.aux_hetero:
                if len(members) != 1 or args.planner != "belief":
                    parser.error("--aux-members/--aux-hetero need one --checkpoint and --planner belief")
                groups = [(variant, None, args.aux_members or [])]
                for group in args.aux_hetero or []:
                    if len(group) < 3 or group[0] not in SCHEMES or not extras(group[0]).get("aux_goal"):
                        parser.error("--aux-hetero needs VARIANT K CHECKPOINT... with an aux_goal variant")
                    if feature_key(group[0]) != feature_key(variant) or not audio_inputs_cover(variant, group[0]):
                        parser.error(f"--aux-hetero variant {group[0]} sees different features than {variant}")
                    groups.append((group[0], float(group[1]), [Path(c) for c in group[2:]]))
                extra, scales, hetero = [], [], []
                for member_variant, scale, checkpoints in groups:
                    for checkpoint in checkpoints:
                        if run_options(checkpoint) != run_options(args.checkpoint[0]):
                            parser.error("--aux-members/--aux-hetero differ in evaluation options")
                        member = build_policy(envs, config, features, member_variant, device).eval()
                        load_policy(member, checkpoint, official)
                        extra.append(member)
                        scales.append(scale)
                        if scale is not None:
                            hetero.append({"variant": member_variant, "distance_scale": scale,
                                           "checkpoint": str(checkpoint)})
                policy = AuxBundle(policy, extra, scales).eval()
            if len(members) > 1 and (args.save_logits or args.oracle_waypoints):
                parser.error("--save-logits/--oracle-waypoints are single-policy diagnostics")
        if args.temperature is not None and not args.temperature > 0:
            parser.error("--temperature must be positive")
        if args.save_logits:
            if args.temperature is None:
                parser.error("--save-logits needs --temperature")
            global LOGITS
            LOGITS = []
        data = evaluate(
            envs, policy, features, device, args.limit, args.sample, seed=args.seed,
            temperature=args.temperature, trace=args.trace, oracle=args.oracle_waypoints,
            planner=None if not args.planner else {
                "mode": args.planner, "handover": args.handover,
                "kappa": args.belief_kappa, "sigma": args.belief_sigma,
                "engage_after": args.engage_after, "decay": args.belief_decay,
                "min_conf": args.belief_confidence, "calibrated": args.belief_calibrated,
                "robust": args.belief_robust, "target": args.belief_target, "temper": args.belief_temper,
                "max_dist": args.planner_max_dist, "level_model": args.level_model,
                "level_alphas": args.level_alphas, "level_score": args.level_score, "level_a_prior": args.level_a_prior,
                "far_path_sim": args.far_path_sim, "log_path": args.log_path,
                "prior": json.loads(args.belief_prior.read_text()) if args.belief_prior else None},
        )
        if args.save_logits:
            torch.save(torch.cat(LOGITS), args.save_logits)
        if STOP_GATE:
            data["stop_gate"] = {"tau": args.stop_gate, "source": args.stop_gate_source,
                                 "gated_decisions": STOP_GATE["gated_steps"]}
        if args.planner:
            data["planner"] = {"mode": args.planner, "handover_m": args.handover,
                               "kappa": args.belief_kappa, "sigma": args.belief_sigma,
                               "planner_depth": True, "planner_graph": bool(args.planner_graph),
                               "obstacle_radius": args.obstacle_radius, "obstacle_cost": args.obstacle_cost,
                               "edge_cost": args.edge_cost, "edge_strong": args.edge_strong,
                               "scan_radius": args.scan_radius, "unknown_cost": args.unknown_cost, "depth_stride": args.depth_stride,
                               "engage_after": args.engage_after, "decay": args.belief_decay,
                               "belief_confidence": args.belief_confidence,
                               "belief_target": args.belief_target, "belief_temper": args.belief_temper,
                               "planner_max_dist": args.planner_max_dist,
                               "level_model": args.level_model, "level_alphas": args.level_alphas,
                               "level_a_prior": args.level_a_prior,
                               "belief_prior": (str(args.belief_prior), hashlib.sha256(args.belief_prior.read_bytes()).hexdigest())
                               if args.belief_prior else None,
                               "belief_calibrated": args.belief_calibrated,
                               "belief_robust": args.belief_robust,
                               "belief_robust_table": ROBUST_TABLE,
                               "aux_members": [str(c) for c in (args.aux_members or [])],
                               "aux_hetero": hetero if args.aux_hetero else [],
                               "aux_distance_scale": args.aux_distance_scale}
        data["decoding"] = {"sample": bool(args.sample or args.temperature is not None),
                            "temperature": args.temperature}
        if args.checkpoint and len(args.checkpoint) > 1:
            data["ensemble"] = {"members": [str(c) for c in args.checkpoint],
                                "pooling": "mean of member log-probabilities, renormalised"}
        write_json(args.out / "metrics.json", data)
        print(json.dumps(data["summary"], sort_keys=True), flush=True)
    finally:
        envs.close()


if __name__ == "__main__":
    main()
