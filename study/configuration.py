"""Match the upstream Replica task and PPO settings across variants."""

from pathlib import Path

import soundspaces  # Register Replica datasets, sensors, metrics, and simulator.

from ss_baselines.av_nav.config.default import get_config


UPSTREAM_CONFIG = "ss_baselines/av_nav/config/audionav/replica/train_telephone/audiogoal_depth.yaml"
SCHEMES = {
    "baseline": (False, False, False, False),
    "vision": (True, False, False, False),
    "audio": (False, True, False, False),
    "memory": (False, False, True, False),
    "training": (False, False, False, True),
    "combined": (True, True, True, True),
}
# Variants added after the formal 5M campaign. Each keeps the (vision, audio, memory,
# bc) switches above and may set extra options; the six formal variants have none.
SCHEMES["audio_loud"] = (False, True, False, False)
EXTRAS = {
    "audio_loud": {"loudness": True},
}


def extras(variant):
    return EXTRAS.get(variant, {})


OBSERVATIONS = ("rgb", "depth", "spectrogram")
STEPS_PER_UPDATE = 750


def replica_config(
    run_dir,
    cache,
    split="train_multiple",
    *,
    split_path=None,
    seed=101,
    workers=5,
    waveform=False,
    official_depth=False,
    rendered=True,
):
    config = get_config(UPSTREAM_CONFIG, model_dir=str(run_dir))
    config.defrost()
    config.SEED = seed
    config.TASK_CONFIG.SEED = seed
    config.TASK_CONFIG.ENVIRONMENT.MAX_EPISODE_SECONDS = 0
    config.NUM_PROCESSES = workers
    config.SENSORS = ["DEPTH_SENSOR"] if official_depth else ["RGB_SENSOR", "DEPTH_SENSOR"]
    config.VISUALIZATION_OPTION = []
    config.VIDEO_OPTION = []
    config.EVAL.SPLIT = split
    config.EVAL.USE_CKPT_CONFIG = False
    config.TASK_CONFIG.DATASET.SPLIT = split
    if split != "train_multiple":
        config.TASK_CONFIG.ENVIRONMENT.ITERATOR_OPTIONS.SHUFFLE = False
    if split_path is not None:
        config.TASK_CONFIG.DATASET.DATA_PATH = str(Path(split_path).resolve())
    config.TASK_CONFIG.SIMULATOR.SCENE_OBSERVATION_DIR = str(Path(cache).resolve())
    config.TASK_CONFIG.SIMULATOR.USE_RENDERED_OBSERVATIONS = rendered
    config.TASK_CONFIG.SIMULATOR.AGENT_0.SENSORS = config.SENSORS
    if waveform:
        config.TASK_CONFIG.TASK.SENSORS = ["AUDIOGOAL_SENSOR"]
        config.TASK_CONFIG.TASK.GOAL_SENSOR_UUID = "audiogoal"
    config.freeze()
    return config
