"""Train the controlled Replica matrix using the upstream PPO implementation."""

import argparse
import hashlib
import json
import math
import os
import pickle
import random
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from ss_baselines.av_nav.ppo.ppo import PPO
from ss_baselines.common.env_utils import construct_envs
from ss_baselines.common.rollout_storage import RolloutStorage
from study.configuration import SCHEMES, STEPS_PER_UPDATE, extras, replica_config, waveform_mode
from study.evaluate import build_policy, configure_runtime, evaluate, evaluation_envs, write_json
from study.features import features_for
from study.policy import recurrent_shape
from study.worker import StudyEnv


def save_torch(data, output):
    temporary = output.with_suffix(f".{os.getpid()}.part")
    torch.save(data, temporary)
    os.replace(temporary, output)


def storage(envs, features, policy, steps, device, checkpoint=None):
    layers, width = recurrent_shape(policy)
    rollouts = RolloutStorage(
        steps, envs.num_envs, features.observation_space(envs.observation_spaces[0]),
        envs.action_spaces[0], width, layers,
    )
    rollouts.to(device)
    rollouts.masks[0].zero_()
    observations = envs.reset() if checkpoint is None else envs.call(
        ["restore"] * envs.num_envs,
        [{"snapshot": state} for state in checkpoint["workers"]],
    )
    for name, value in features(observations).items():
        rollouts.observations[name][0].copy_(value)
    if checkpoint is not None:
        for target, saved in (
            (rollouts.recurrent_hidden_states, "memory"),
            (rollouts.prev_actions, "previous_actions"),
            (rollouts.masks, "masks"),
        ):
            target[0].copy_(checkpoint[saved])
    return rollouts


@torch.no_grad()
def collect(envs, policy, features, rollouts, recent, ongoing, expert=False, trace=False,
            expert_prob=1.0, mix_rng=None, durations=None):
    device = rollouts.masks.device
    digest = hashlib.sha256()
    for i in range(rollouts.num_steps):
        if trace:
            digest.update(repr(envs.call(["trace"] * envs.num_envs)).encode())
            digest.update(torch.cuda.get_rng_state(device).numpy().tobytes())
            digest.update(pickle.dumps(
                (random.getstate(), np.random.get_state(), torch.get_rng_state().numpy()), protocol=4
            ))
        batch = {sensor: values[i] for sensor, values in rollouts.observations.items()}
        values, actions, log_prob, state = policy.act(
            batch, rollouts.recurrent_hidden_states[i], rollouts.prev_actions[i],
            rollouts.masks[i], deterministic=expert and expert_prob >= 1.0,
        )
        if expert:
            labels = envs.call([("expert_action" if expert_prob >= 1.0 else "expert_action_closed_loop")]
                               * envs.num_envs)
            if expert_prob >= 1.0:
                picks = labels
            else:  # DAgger: act with the expert with probability expert_prob, label with the expert
                own = actions.flatten().tolist()
                picks = [e if mix_rng.random() < expert_prob else a for e, a in zip(labels, own)]
            actions = torch.as_tensor(labels, dtype=torch.long, device=device).view(-1, 1)
        else:
            picks = actions.flatten().tolist()
        observations, rewards, done, infos = zip(*envs.step(picks))
        if durations is not None:  # SMDP waypoints: low steps spent by each decision
            durations[i].copy_(torch.as_tensor([float(info.get("low_steps", 1)) for info in infos],
                                               device=device).view(-1, 1))
        for idx, reward in enumerate(rewards):
            ongoing[idx] += reward
            if done[idx]:
                recent.append((ongoing[idx], float(infos[idx]["success"])))
                ongoing[idx] = 0.0
        rollouts.insert(
            features(observations), state, actions, log_prob, values,
            torch.as_tensor(rewards, dtype=torch.float32, device=device).view(-1, 1),
            torch.as_tensor([not flag for flag in done], dtype=torch.float32, device=device).view(-1, 1),
        )
    return digest.hexdigest() if trace else None


def bc_update(policy, optimizer, rollouts, max_grad_norm, epochs=1, critic=False, cfg=None):
    """Behaviour cloning on the expert labels of one rollout. With critic=True the value
    head also regresses the discounted returns of the rollout (GAE targets), so PPO does
    not start from an untrained critic."""
    if critic:
        with torch.no_grad():
            last = {sensor: values[-1] for sensor, values in rollouts.observations.items()}
            next_value = policy.get_value(last, rollouts.recurrent_hidden_states[-1],
                                          rollouts.prev_actions[-1], rollouts.masks[-1]).detach()
        rollouts.compute_returns(next_value, cfg.use_gae, cfg.gamma, cfg.tau)
    dummy_advantages = torch.zeros_like(rollouts.rewards)
    for _ in range(epochs):
        batch, state, actions, previous, _, returns, masks, _, _ = next(
            rollouts.recurrent_generator(dummy_advantages, 1)
        )
        value, log_prob, _, _ = policy.evaluate_actions(batch, state, previous, masks, actions)
        loss = -log_prob.mean()
        if critic:
            loss = loss + 0.5 * (returns - value).pow(2).mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
        optimizer.step()
    return float(loss.item())


def smdp_returns(rollouts, next_value, durations, gamma, tau):
    """GAE with a per-decision discount gamma**k, k = low steps spent by that decision."""
    rollouts.value_preds[-1] = next_value
    gae = 0
    for step in reversed(range(rollouts.rewards.size(0))):
        discount = gamma ** durations[step]
        delta = (rollouts.rewards[step]
                 + discount * rollouts.value_preds[step + 1] * rollouts.masks[step + 1]
                 - rollouts.value_preds[step])
        gae = delta + discount * tau * rollouts.masks[step + 1] * gae
        rollouts.returns[step] = gae + rollouts.value_preds[step]


def ppo_update(agent, rollouts, cfg, durations=None):
    with torch.no_grad():
        last = {sensor: values[-1] for sensor, values in rollouts.observations.items()}
        next_value = agent.actor_critic.get_value(
            last, rollouts.recurrent_hidden_states[-1], rollouts.prev_actions[-1],
            rollouts.masks[-1],
        ).detach()
    if durations is not None:
        if not cfg.use_gae:
            raise ValueError("SMDP waypoints need GAE")
        smdp_returns(rollouts, next_value, durations, cfg.gamma, cfg.tau)
    else:
        rollouts.compute_returns(next_value, cfg.use_gae, cfg.gamma, cfg.tau)
    value, action, entropy = agent.update(rollouts)
    losses = {"policy_loss": action, "value_loss": value, "entropy": entropy}
    if isinstance(agent, AuxPPO):
        losses["aux_goal_loss"] = agent.last_aux_loss
    return losses


AUX_KEY = "pointgoal_with_gps_compass"


def aux_goal_target(polar):
    """(distance, bearing) from the POLAR pointgoal sensor -> (log(1 + d), cos, sin)."""
    return torch.stack((torch.log1p(polar[:, 0]), torch.cos(polar[:, 1]), torch.sin(polar[:, 1])), dim=1)


class AuxPPO(PPO):
    """Upstream PPO plus an auxiliary goal-prediction loss on the same recurrent features.

    A forward hook on the policy net keeps the observations and features of the latest
    gradient-enabled forward pass (PPO's evaluate_actions on a minibatch); before the PPO
    loss is back-propagated, weight * MSE(aux head(features), target) is back-propagated
    on the same graph, so the gradients add up and are clipped together in before_step.
    The PPO terms are unchanged."""

    def __init__(self, *args, aux_weight, **kwargs):
        super().__init__(*args, **kwargs)
        self.aux_weight = float(aux_weight)
        self._stash = None
        self._aux_sum, self._aux_count = 0.0, 0
        self.actor_critic.net.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        if torch.is_grad_enabled():
            self._stash = (inputs[0], output[0])

    def before_backward(self, loss):
        observations, features = self._stash
        self._stash = None
        target = aux_goal_target(observations[AUX_KEY].float())
        aux = (self.actor_critic.aux_goal_head(features) - target).pow(2).sum(1).mean()
        (self.aux_weight * aux).backward(retain_graph=True)
        self._aux_sum += float(aux.item())
        self._aux_count += 1

    def update(self, rollouts):
        self._aux_sum, self._aux_count = 0.0, 0
        result = super().update(rollouts)
        self.last_aux_loss = self._aux_sum / max(self._aux_count, 1)
        return result


def make_ppo(policy, cfg, aux_weight=None):
    if aux_weight:
        return AuxPPO(
            policy, cfg.clip_param, cfg.ppo_epoch, cfg.num_mini_batch, cfg.value_loss_coef,
            cfg.entropy_coef, cfg.lr, cfg.eps, cfg.max_grad_norm, aux_weight=aux_weight,
        )
    return PPO(
        policy, cfg.clip_param, cfg.ppo_epoch, cfg.num_mini_batch, cfg.value_loss_coef,
        cfg.entropy_coef, cfg.lr, cfg.eps, cfg.max_grad_norm,
    )


def validation(policy, features, audio, run_dir, cache, device, limit, sample=False, sharding="scene",
               spatial_map=False, dataset="replica", scenes=None, split="val_multiple_unheard",
               waypoints=0):
    config = replica_config(
        run_dir, cache, split, seed=2027, workers=4, waveform=audio,
        spatial_map=spatial_map, dataset=dataset, waypoints=waypoints,
    )
    envs = evaluation_envs(config, sharding, scenes)
    policy.eval()
    try:
        if not sample:
            return evaluate(envs, policy, features, device, limit=limit, gamma=config.RL.PPO.gamma)
        # Sampled validation draws actions from the global torch RNG. Fork it so the
        # training stream is unchanged and every validation uses the same action noise.
        with torch.random.fork_rng(devices=[device]):
            torch.manual_seed(2027)
            return evaluate(envs, policy, features, device, limit=limit, sample=True,
                            gamma=config.RL.PPO.gamma)
    finally:
        envs.close()
        policy.train()


def snapshot_state(envs, rollouts, agent, bc_optimizer, update, best, recent, ongoing):
    return {
        "state_dict": agent.actor_critic.state_dict(),
        "optimizer": agent.optimizer.state_dict(),
        "bc_optimizer": None if bc_optimizer is None else bc_optimizer.state_dict(),
        "update": update,
        "best_spl": best,
        "recent": list(recent),
        "ongoing": ongoing,
        "workers": envs.call(["checkpoint"] * envs.num_envs),
        "memory": rollouts.recurrent_hidden_states[0].cpu(),
        "previous_actions": rollouts.prev_actions[0].cpu(),
        "masks": rollouts.masks[0].cpu(),
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all(),
    }


def train(args):
    configure_runtime(args.seed)
    ex = extras(args.variant)
    config = replica_config(args.out, args.cache, ex.get("train_split", "train_multiple"),
                            seed=args.seed, waveform=waveform_mode(args.variant),
                            workers=ex.get("num_envs", 5), spatial_map=ex.get("spatial_map", False),
                            dataset=ex.get("dataset", "replica"), waypoints=ex.get("waypoints", 0))
    config.defrost()
    for key in ("lr", "entropy_coef", "clip_param", "ppo_epoch", "num_mini_batch", "value_loss_coef"):
        if key in ex:
            config.RL.PPO[key] = ex[key]
    if "gain_aug_db" in ex:  # training environments only; validation builds its own config
        config.STUDY_GAIN_AUG_DB = float(ex["gain_aug_db"])
    if "novelty_bonus" in ex:  # training environments only (study.worker.StudyEnv)
        config.STUDY_NOVELTY_BONUS = float(ex["novelty_bonus"])
    if "scene_weighting" in ex:  # training environments only (study.worker)
        config.STUDY_SCENE_WEIGHTING = ex["scene_weighting"]
    if ex.get("aux_goal"):  # training environments only: privileged label for the auxiliary loss
        sensors = list(config.TASK_CONFIG.TASK.SENSORS)
        if "POINTGOAL_WITH_GPS_COMPASS_SENSOR" not in sensors:
            sensors.append("POINTGOAL_WITH_GPS_COMPASS_SENSOR")
        config.TASK_CONFIG.TASK.SENSORS = sensors
        config.TASK_CONFIG.TASK.POINTGOAL_WITH_GPS_COMPASS_SENSOR.GOAL_FORMAT = "POLAR"
        config.TASK_CONFIG.TASK.POINTGOAL_WITH_GPS_COMPASS_SENSOR.DIMENSIONALITY = 2
    if args.smoke_scenes:  # smoke only (enforced in main): train on these scenes
        config.TASK_CONFIG.DATASET.CONTENT_SCENES = list(args.smoke_scenes)
    config.freeze()
    cfg = config.RL.PPO
    steps_per_update = config.NUM_PROCESSES * cfg.num_steps
    assert steps_per_update == STEPS_PER_UPDATE or "num_envs" in ex
    total = args.steps // steps_per_update
    if total < 1:
        raise ValueError("Training budget must include a complete rollout")
    config.defrost()
    config.NUM_UPDATES = total
    config.freeze()
    vision, audio, _, bc = SCHEMES[args.variant]
    bc_steps = int(total * ex.get("bc_fraction", 0.1)) if bc else 0
    if args.smoke and bc:
        if total < 2:
            raise ValueError("BC smoke requires at least two updates")
        bc_steps = max(1, bc_steps)
    val_updates = {math.ceil(total * checkpoint / 5) for checkpoint in range(1, 6)}
    if args.smoke:
        val_updates = {total}
    recipe_path = args.out / "recipe.json"
    recipe = {
        "variant": args.variant, "seed": args.seed, "steps": total * steps_per_update,
        "bc_steps": bc_steps * steps_per_update, "steps_per_update": steps_per_update,
        "updates": total, "ppo_optimizer_updates": (total - bc_steps) * cfg.ppo_epoch * cfg.num_mini_batch,
        "bc_optimizer_updates": bc_steps, "environment_config": config.dump(),
        "val_updates": sorted(val_updates), "precision": "float32", "tf32": False,
        "attention": "math_sdpa", "mha_fastpath": False,
        "smoke": args.smoke,
    }
    # Keys added after the formal 5M campaign appear only when non-default, so the
    # recipes of earlier runs remain byte-identical.
    if args.val_sample:
        recipe["val_action_selection"] = "sampled"
    if args.keep_val_weights:
        recipe["keep_val_weights"] = True
    if ex:
        recipe["extras"] = ex
    if ex.get("init_from"):  # warm start: record exactly which weights the network starts from
        init_path = Path(ex["init_from"].format(seed=args.seed))
        recipe["init_checkpoint"] = {"path": str(init_path),
                                     "sha256": hashlib.sha256(init_path.read_bytes()).hexdigest()}
    if args.encoder_precision != "float32":
        recipe["encoder_precision"] = args.encoder_precision
    if args.feature_cache:
        recipe["feature_cache"] = True
    if args.eval_sharding != "scene":
        recipe["eval_sharding"] = args.eval_sharding
    if args.resume:
        if json.loads(recipe_path.read_text()) != recipe:
            raise ValueError("Checkpoint recipe differs from the existing run")
    else:
        write_json(recipe_path, recipe)
    device = torch.device("cuda:0")
    envs = construct_envs(config.clone(), StudyEnv)
    try:
        features = features_for(args.variant, device, args.encoder_precision, cache_vision=args.feature_cache)
        policy = build_policy(envs, config, features, args.variant, device)
        if ex.get("init_from") and not args.resume:
            # Warm start from a trained reactive policy of the same seed: every network weight
            # (encoders, map CNN, GRU) is loaded strictly; the action head and critic stay fresh
            # because the action space (waypoints) and the value scale per decision differ.
            weights = torch.load(recipe["init_checkpoint"]["path"], map_location="cpu",
                                 weights_only=False)["state_dict"]
            if ex.get("init_full"):  # same action space: continue the whole policy (head + critic)
                policy.load_state_dict(weights, strict=True)
            policy.net.load_state_dict({k[4:]: v for k, v in weights.items() if k.startswith("net.")},
                                       strict=True)
            if ex.get("init_head"):
                # Hybrid action space (study.waypoints primitives): copy the reactive head
                # (STOP, MOVE_FORWARD, TURN_LEFT, TURN_RIGHT) into the centre cell and the three
                # primitive actions, start the waypoint logits at a low bias, and keep the critic.
                head = policy.action_distribution.linear
                grid = head.out_features - 3
                src_w = weights["action_distribution.linear.weight"]
                src_b = weights["action_distribution.linear.bias"]
                if src_w.shape[0] != 4 or grid != int(round(grid ** 0.5)) ** 2:
                    raise ValueError("init_head expects a 4-action source and a grid + 3 primitives head")
                with torch.no_grad():
                    head.bias.fill_(float(ex["init_head"]["waypoint_bias"]))
                    for dst, src in ((grid // 2, 0), (grid, 1), (grid + 1, 2), (grid + 2, 3)):
                        head.weight[dst] = src_w[src]
                        head.bias[dst] = src_b[src]
                policy.critic.load_state_dict({k[7:]: v for k, v in weights.items()
                                               if k.startswith("critic.")}, strict=True)
        mix_rng = random.Random(args.seed * 7919 + 17)  # DAgger mixing, derived from the seed only
        agent = make_ppo(policy, cfg, ex.get("aux_goal"))
        bc_optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.lr, eps=cfg.eps) if bc_steps else None
        state_paths = [args.out / f"resume-{slot}.pth" for slot in (0, 1)]
        checkpoint = None
        if args.resume:
            existing = [path for path in state_paths if path.is_file()]
            if not existing:
                raise FileNotFoundError("No complete checkpoint in run directory")
            newest = max(existing, key=lambda path: path.stat().st_mtime_ns)
            checkpoint = torch.load(newest, map_location="cpu", weights_only=False)
            policy.load_state_dict(checkpoint["state_dict"], strict=True)
            agent.optimizer.load_state_dict(checkpoint["optimizer"])
            if bc_optimizer is not None:
                if checkpoint["bc_optimizer"] is None:
                    bc_optimizer = None
                else:
                    bc_optimizer.load_state_dict(checkpoint["bc_optimizer"])
        rollouts = storage(envs, features, policy, cfg.num_steps, device, checkpoint=checkpoint)
        smdp = isinstance(ex.get("waypoints"), dict) and ex["waypoints"].get("smdp")
        durations = torch.ones_like(rollouts.rewards) if smdp else None
        started = time.monotonic()
        best = -1.0
        recent = deque(maxlen=100)
        ongoing = [0.0] * envs.num_envs
        validate_seconds = 0.0
        since_save = started
        prior = 0
        if checkpoint is not None:
            prior = checkpoint["update"]
            best = checkpoint["best_spl"]
            recent.extend(checkpoint["recent"])
            ongoing = checkpoint["ongoing"]
            random.setstate(checkpoint["python_rng"])
            np.random.set_state(checkpoint["numpy_rng"])
            torch.set_rng_state(checkpoint["torch_rng"])
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
            del checkpoint
        for update in range(prior + 1, total + 1):
            use_expert = update <= bc_steps
            before_rollout = time.monotonic()
            expert_prob = 1.0
            if use_expert and ex.get("dagger"):
                expert_prob = 1.0 - (update - 1) / max(1, bc_steps)
            trace = collect(envs, policy, features, rollouts, recent, ongoing, use_expert,
                            trace=args.trace, expert_prob=expert_prob, mix_rng=mix_rng,
                            durations=durations)
            after_rollout = time.monotonic()
            if use_expert:
                losses = {"bc_loss": bc_update(policy, bc_optimizer, rollouts, cfg.max_grad_norm,
                                               epochs=ex.get("bc_epochs", 1),
                                               critic=ex.get("bc_critic", False), cfg=cfg)}
            else:
                decay = 1.0 - (update - bc_steps - 1) / (total - bc_steps)
                warm = ex.get("lr_warmup_updates", 0)
                warm_factor = min(1.0, (update - bc_steps) / warm) if warm else 1.0
                if cfg.use_linear_clip_decay:
                    agent.clip_param = cfg.clip_param * decay
                if cfg.use_linear_lr_decay:
                    for group in agent.optimizer.param_groups:
                        group["lr"] = cfg.lr * decay * warm_factor
                losses = ppo_update(agent, rollouts, cfg, durations)
            rollouts.after_update()
            if not all(math.isfinite(loss) for loss in losses.values()):
                raise RuntimeError(f"Non-finite loss at update {update}: {losses}")
            if use_expert and update == bc_steps:
                recent.clear()
                bc_optimizer = None
            interaction = update * steps_per_update
            update_row = {
                "stage": "bc" if use_expert else "ppo",
                "update": update, "steps": interaction, "samples_per_epoch": steps_per_update,
                "segment": os.environ.get("SLURM_JOB_ID"),
                "seconds": time.monotonic() - started,
                "rollout_seconds": after_rollout - before_rollout,
                "optimizer_seconds": time.monotonic() - after_rollout,
                "validation_seconds": validate_seconds,
                "mean_recent_reward": float(np.mean([r for r, _ in recent])) if recent else None,
                "mean_recent_success": float(np.mean([s for _, s in recent])) if recent else None,
                **losses,
            }
            if trace is not None:
                update_row["trajectory_rng_sha256"] = trace
            if durations is not None:  # SMDP waypoints: low steps per decision in this rollout
                update_row["mean_low_steps"] = float(durations.mean())
                update_row["multi_step_fraction"] = float((durations > 1).float().mean())
            with (args.out / "train.jsonl").open("a") as log:
                log.write(json.dumps(update_row, allow_nan=False) + "\n")
            if args.smoke or update % 10 == 0:
                print(json.dumps(update_row, allow_nan=False), flush=True)
            if update in val_updates:
                start_validation = time.monotonic()
                scores = validation(policy, features, waveform_mode(args.variant), args.out, args.cache,
                                    device, args.val_limit,
                                    sample=args.val_sample, sharding=args.eval_sharding,
                                    spatial_map=ex.get("spatial_map", False),
                                    dataset=ex.get("dataset", "replica"), scenes=args.smoke_val_scenes,
                                    split=ex.get("val_split", "val_multiple_unheard"),
                                    waypoints=ex.get("waypoints", 0))
                validate_seconds += time.monotonic() - start_validation
                write_json(args.out / f"val-{interaction:09d}.json", scores)
                val_spl = scores["summary"]["spl"]
                if args.keep_val_weights:
                    save_torch({"state_dict": policy.state_dict(), "steps": interaction,
                                "val_spl": val_spl}, args.out / f"val-{interaction:09d}.pth")
                if val_spl > best:
                    best = val_spl
                    save_torch({"state_dict": policy.state_dict(), "steps": interaction,
                                "val_spl": best}, args.out / "best.pth")
                print(f"Validation {interaction}: SPL {val_spl:.5f} ({validate_seconds:.1f}s cumulative)",
                      flush=True)
            now = time.monotonic()
            if (update == total or update in val_updates or now - since_save >= 600
                    or update == args.stop_after):
                target = min(state_paths, key=lambda p: p.stat().st_mtime_ns if p.is_file() else 0)
                save_torch(snapshot_state(envs, rollouts, agent, bc_optimizer,
                                          update, best, recent, ongoing), target)
                since_save = now
            if update == args.stop_after:
                return
        save_torch({"state_dict": policy.state_dict(), "steps": total * steps_per_update},
                   args.out / "last.pth")
        if args.smoke:
            loaded = torch.load(args.out / "last.pth", map_location=device, weights_only=True)
            policy.load_state_dict(loaded["state_dict"], strict=True)
        write_json(args.out / "completed.json", {
            "training_seconds": time.monotonic() - started,
            "validation_seconds": validate_seconds,
            "peak_cuda_bytes": torch.cuda.max_memory_allocated(device),
            "best_spl": best,
        })
    finally:
        envs.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variant", choices=SCHEMES, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--val-limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--val-sample", action="store_true",
                        help="select checkpoints by sampled-action validation SPL")
    parser.add_argument("--encoder-precision", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--eval-sharding", choices=("scene", "episode"), default="scene")
    parser.add_argument("--feature-cache", action="store_true",
                        help="encode each distinct frame once with the frozen vision encoder")
    parser.add_argument("--keep-val-weights", action="store_true",
                        help="keep the weights of every validation checkpoint")
    parser.add_argument("--smoke-scenes", nargs="+",
                        help="smoke only: restrict training and validation to these scenes")
    parser.add_argument("--smoke-val-scenes", nargs="+",
                        help="smoke only: restrict validation episodes to these scenes")
    args = parser.parse_args()
    if (args.smoke_scenes or args.smoke_val_scenes) and not args.smoke:
        parser.error("--smoke-scenes / --smoke-val-scenes are only valid with --smoke")
    if (args.out / "recipe.json").exists() and not args.resume:
        raise FileExistsError(f"Training output already exists: {args.out}")
    if not args.smoke and (args.val_limit is not None or args.stop_after is not None or args.trace):
        parser.error("--val-limit, --stop-after, and --trace are only valid with --smoke")
    args.out.mkdir(parents=True, exist_ok=True)
    train(args)


if __name__ == "__main__":
    main()
