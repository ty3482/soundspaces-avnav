"""Verify finished training traces and checkpoint exports before retention."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import torch
from gym import spaces
from habitat import Config
from habitat.core.registry import registry

from soundspaces.tasks.nav import AudioGoalSensor, SpectrogramSensor
from study.configuration import SCHEMES
from study.features import FrozenFeatures
from study.policy import make_policy
from study.reproduction import file_hash
from study.summarize import SEEDS, VARIANTS


def build_policy(recipe, features):
    config = Config.load_cfg(recipe["environment_config"])
    simulator = config.TASK_CONFIG.SIMULATOR
    sensors = {}
    for name in ("rgb", "depth"):
        sensor = getattr(simulator, name.upper() + "_SENSOR")
        sensors[name] = registry.get_sensor(sensor.TYPE)(sensor).observation_space
    task = config.TASK_CONFIG.TASK
    sim = SimpleNamespace(config=simulator)
    if SCHEMES[recipe["variant"]][1]:
        audio_sensor = AudioGoalSensor(sim=sim, config=task.AUDIOGOAL_SENSOR)
    else:
        audio_sensor = SpectrogramSensor(sim=sim, config=task.SPECTROGRAM_SENSOR)
    sensors[audio_sensor.uuid] = audio_sensor.observation_space
    mapped = features.observation_space(spaces.Dict(sensors))
    action_class = registry.get_action_space_configuration(simulator.ACTION_SPACE_CONFIG)
    actions = spaces.Discrete(len(action_class(simulator).get()))
    vision, audio, memory, _ = SCHEMES[recipe["variant"]]
    return make_policy(mapped, actions, config.RL.PPO.hidden_size,
                       vision=vision, audio=audio, memory=memory)


def verify_training(run, recipe):
    counts = Counter()
    step_size = recipe["steps_per_update"]
    with (run / "train.jsonl").open() as stream:
        for update, line in enumerate(stream, start=1):
            row = json.loads(line)
            stage = "bc" if row["steps"] <= recipe["bc_steps"] else "ppo"
            if (row["update"] != update or row["steps"] != update * step_size
                    or row["samples_per_epoch"] != step_size or row["stage"] != stage):
                raise ValueError(f"Unexpected training budget or phase in {run} at {update}")
            keys = ("bc_loss",) if stage == "bc" else ("policy_loss", "value_loss", "entropy")
            if not all(math.isfinite(row[key]) for key in keys):
                raise ValueError(f"Non-finite training loss in {run} at {update}")
            counts[stage] += 1
    if sum(counts.values()) * step_size != recipe["steps"]:
        raise ValueError(f"Incomplete training trace in {run}")

    validations = {}
    for update in recipe["val_updates"]:
        step = update * step_size
        path = run / f"val-{step:09d}.json"
        summary = json.loads(path.read_text())["summary"]
        if summary["episodes"] != 500 or not all(math.isfinite(x) for x in summary.values()):
            raise ValueError(f"Invalid validation metrics: {path}")
        validations[step] = summary["spl"]
    selection = max(validations, key=validations.get)
    completion = json.loads((run / "completed.json").read_text())
    if completion["best_spl"] != validations[selection]:
        raise ValueError(f"Unexpected validation SPL used for checkpoint selection in {run}")
    return selection, validations[selection], counts


def equal_weights(left, right):
    return left.keys() == right.keys() and all(
        left[key].dtype == right[key].dtype and torch.equal(left[key], right[key])
        for key in left
    )


def audit(run, recipe, features):
    selection, score, counts = verify_training(run, recipe)
    policy = build_policy(recipe, features)
    best_path, last_path = run / "best.pth", run / "last.pth"
    best = torch.load(best_path, map_location="cpu", weights_only=True)
    last = torch.load(last_path, map_location="cpu", weights_only=True)
    if (best.keys() != {"state_dict", "steps", "val_spl"} or best["steps"] != selection
            or best["val_spl"] != score or last.keys() != {"state_dict", "steps"}
            or last["steps"] != recipe["steps"]):
        raise ValueError(f"Invalid checkpoint metadata in {run}")
    for weights in (best["state_dict"], last["state_dict"]):
        if not all(torch.isfinite(tensor).all().item() for tensor in weights.values()):
            raise ValueError(f"Non-finite weights in {run}")
        policy.load_state_dict(weights, strict=True)
    resume = {}
    matched = set()
    for path in sorted(run.glob("resume-*.pth")):
        # These are locally generated optimizer and sampler states.
        state = torch.load(path, map_location="cpu", weights_only=False)
        step = state["update"] * recipe["steps_per_update"]
        resume[path.name] = {"steps": step, "sha256": file_hash(path)}
        for name, export in (("best", best), ("last", last)):
            if export["steps"] == step:
                if not equal_weights(export["state_dict"], state["state_dict"]):
                    raise ValueError(f"{name} export differs from {path}")
                matched.add(name)
    if "last" not in matched or len(resume) != 2:
        raise ValueError(f"Missing rolling checkpoint for final weights in {run}")
    return {
        "training_updates_by_phase": counts,
        "best_steps": selection,
        "best_validation_spl": score,
        "best_sha256": file_hash(best_path),
        "last_sha256": file_hash(last_path),
        "rolling_checkpoints": resume,
        "rolling_match": sorted(matched),
        "best_last_identical": equal_weights(best["state_dict"], last["state_dict"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = {}
    features = {}
    for variant in VARIANTS:
        for seed in SEEDS:
            run = args.runs / f"{variant}-{seed}"
            if not (run / ".COMPLETE").is_file():
                if args.partial:
                    continue
                raise ValueError(f"Incomplete run: {run}")
            recipe = json.loads((run / "recipe.json").read_text())
            pair = SCHEMES[variant][:2]
            if pair not in features:
                features[pair] = FrozenFeatures(torch.device("cpu"), *pair)
            data[run.name] = audit(run, recipe, features[pair])
            print(f"Verified checkpoint exports and training in {run.name}", flush=True)
    with args.out.open("x") as target:
        json.dump(data, target, indent=2, allow_nan=False)
        target.write("\n")


if __name__ == "__main__":
    main()
