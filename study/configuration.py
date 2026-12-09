"""Match the upstream Replica task and PPO settings across variants."""

from pathlib import Path

import soundspaces  # Register Replica datasets, sensors, metrics, and simulator.

from ss_baselines.av_nav.config.default import get_config


UPSTREAM_CONFIG = "ss_baselines/av_nav/config/audionav/replica/train_telephone/audiogoal_depth.yaml"
# Official SoundSpaces v0.1.2 MP3D task (copied verbatim from upstream commit 6656362):
# 1 m grid (forward step), 16 kHz RIRs, scenes in data/scene_datasets/mp3d.
UPSTREAM_CONFIG_MP3D = "ss_baselines/av_nav/config/audionav/mp3d/train_telephone/audiogoal_depth.yaml"
# MP3D RIRs are kept as one uncompressed tar per scene plus a member index
# (study/fetch: data/binaural_rirs_tar/<scene>.tar, .index.json); see soundspaces/simulator.py.
MP3D_RIR_TAR = "tar:data/binaural_rirs_tar"
# The official per-scene RIR archive of this MP3D training scene is corrupt on the server
# (binaural_rirs/mp3d/1pXnuDYAj8r.tar.gz: correct size, first 880 MB zeros, not gzip; checked
# twice on 2026-12-04). It holds 0.44% of train_multiple episodes and no val/test episodes,
# so MP3D training uses the other 56 training scenes.
MP3D_EXCLUDED_SCENES = ("1pXnuDYAj8r",)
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
# Stage-A screening variants (docs/research-plan.md). Memory:
SCHEMES["mem_gtrxl"] = (False, False, True, False)
EXTRAS["mem_gtrxl"] = {"tf_gated": True, "lr_warmup_updates": 100}
SCHEMES["mem_gtrxl_lr1e4"] = (False, False, True, False)
EXTRAS["mem_gtrxl_lr1e4"] = {"tf_gated": True, "lr_warmup_updates": 100, "lr": 1.0e-4}
SCHEMES["mem_tf512"] = (False, False, True, False)
EXTRAS["mem_tf512"] = {"tf_width": 512, "tf_window": 64}
SCHEMES["mem_gru2"] = (False, False, False, False)
EXTRAS["mem_gru2"] = {"gru_layers": 2}
# Training:
SCHEMES["bc_critic"] = (False, False, False, True)
EXTRAS["bc_critic"] = {"bc_critic": True, "bc_epochs": 4}
SCHEMES["bc_dagger"] = (False, False, False, True)
EXTRAS["bc_dagger"] = {"bc_critic": True, "bc_epochs": 4, "dagger": True, "bc_fraction": 0.2}
# bc_dagger runs from commits before the scene-keyed expert cache are void (KeyError on
# the first scene switch); bc_dagger_v2 is the same recipe with the fixed expert.
SCHEMES["bc_dagger_v2"] = (False, False, False, True)
EXTRAS["bc_dagger_v2"] = dict(EXTRAS["bc_dagger"])
# BC then PPO with a weaker entropy bonus: in bc_critic the upstream coefficient (0.2)
# drove entropy from 0.29 to ~1.0 within ~100 PPO updates and erased the imitation policy.
SCHEMES["bc_critic_ent05"] = (False, False, False, True)
EXTRAS["bc_critic_ent05"] = {"bc_critic": True, "bc_epochs": 4, "entropy_coef": 0.05}
SCHEMES["bc_critic_ent01"] = (False, False, False, True)
EXTRAS["bc_critic_ent01"] = {"bc_critic": True, "bc_epochs": 4, "entropy_coef": 0.01}
# bc_dagger_v2: training success fell from 0.96 to 0.31 as the expert share decayed and
# the policy validated at SPL 0 after DAgger; the critic term (noisy returns under mixed
# control) likely dominated the clipped gradient. v3: actor-only DAgger, entropy 0.05.
SCHEMES["bc_dagger_v3"] = (False, False, False, True)
EXTRAS["bc_dagger_v3"] = {"bc_critic": False, "bc_epochs": 4, "dagger": True, "bc_fraction": 0.2,
                          "entropy_coef": 0.05}
SCHEMES["ppo_ent05"] = (False, False, False, False)
EXTRAS["ppo_ent05"] = {"entropy_coef": 0.05}
SCHEMES["ppo_ent10"] = (False, False, False, False)
EXTRAS["ppo_ent10"] = {"entropy_coef": 0.1}
SCHEMES["ppo_env9"] = (False, False, False, False)
EXTRAS["ppo_env9"] = {"num_envs": 9}  # 9 training scenes; upstream needs one scene per env
# Vision:
SCHEMES["vis_dino_patch"] = (True, False, False, False)
EXTRAS["vis_dino_patch"] = {"vision_mode": "patch", "vision_res": 126}
SCHEMES["vis_dino_patch224"] = (True, False, False, False)
EXTRAS["vis_dino_patch224"] = {"vision_mode": "patch", "vision_res": 224}
SCHEMES["vis_clip_patch224"] = (True, False, False, False)
EXTRAS["vis_clip_patch224"] = {"vision_backbone": "clip", "vision_mode": "patch", "vision_res": 224}
# Audio:
SCHEMES["aud_tokens"] = (False, True, False, False)
EXTRAS["aud_tokens"] = {"audio_mode": "tokens"}
SCHEMES["aud_hybrid"] = (False, True, False, False)
EXTRAS["aud_hybrid"] = {"audio_hybrid": True}
SCHEMES["aud_gram"] = (False, True, False, False)
EXTRAS["aud_gram"] = {"audio_backbone": "gram"}
SCHEMES["aud_gram_loud"] = (False, True, False, False)
EXTRAS["aud_gram_loud"] = {"audio_backbone": "gram", "loudness": True}


def waveform_mode(variant):
    """Audio inputs a variant needs: False (spectrogram), True (waveform) or 'both'."""
    ex = extras(variant)
    if ex.get("pointgoal"):
        return "pointgoal"
    if ex.get("audio_learned"):
        return True
    if ex.get("binaural_with_cnn"):
        return "both"  # spectrogram for the CNN, waveform for the interaural cues
    if ex.get("audio_binaural"):
        return True
    if not SCHEMES[variant][1]:
        return False
    return "both" if ex.get("audio_hybrid") else True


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
    spatial_map=False,
    dataset="replica",
    waypoints=0,
):
    if dataset not in ("replica", "mp3d"):
        raise ValueError(dataset)
    config = get_config(UPSTREAM_CONFIG if dataset == "replica" else UPSTREAM_CONFIG_MP3D,
                        model_dir=str(run_dir))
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
    if dataset == "mp3d":
        config.TASK_CONFIG.SIMULATOR.AUDIO.BINAURAL_RIR_DIR = MP3D_RIR_TAR
        content = Path("data/datasets/audionav/mp3d/v1") / split / "content"
        if split_path is None and content.is_dir():
            scenes = sorted(p.name[:-len(".json.gz")] for p in content.glob("*.json.gz"))
            kept = [scene for scene in scenes if scene not in MP3D_EXCLUDED_SCENES]
            if len(kept) != len(scenes):
                config.TASK_CONFIG.DATASET.CONTENT_SCENES = kept
    if spatial_map:  # egocentric spatial memory observation (study.spatial_map)
        config.STUDY_SPATIAL_MAP = True
        config.STUDY_SPATIAL_MAP_DEPTH = spatial_map == "depth"
        config.STUDY_SPATIAL_MAP_SIZE = 63 if spatial_map == "wide" else 31
    if waypoints:  # waypoint actions + planner on the agent's map (study.waypoints)
        if not spatial_map:
            raise ValueError("waypoints need the spatial map")
        if isinstance(waypoints, dict):  # {"side": 9, "mask": bool, "max_low": int}
            config.STUDY_WAYPOINTS = int(waypoints["side"])
            config.STUDY_WAYPOINT_MASK = bool(waypoints.get("mask", False))
            if waypoints.get("max_low"):
                config.STUDY_WAYPOINT_MAX_LOW = int(waypoints["max_low"])
            if waypoints.get("primitives"):
                config.STUDY_WAYPOINT_PRIMITIVES = True
            if waypoints.get("smdp"):
                config.STUDY_WAYPOINT_SMDP_GAMMA = float(config.RL.PPO.gamma)
        else:
            config.STUDY_WAYPOINTS = int(waypoints)
    config.TASK_CONFIG.SIMULATOR.SCENE_OBSERVATION_DIR = str(Path(cache).resolve())
    config.TASK_CONFIG.SIMULATOR.USE_RENDERED_OBSERVATIONS = rendered
    config.TASK_CONFIG.SIMULATOR.AGENT_0.SENSORS = config.SENSORS
    if waveform == "pointgoal":  # navigation ceiling: goal vector instead of any audio
        config.TASK_CONFIG.TASK.SENSORS = ["POINTGOAL_WITH_GPS_COMPASS_SENSOR"]
        config.TASK_CONFIG.TASK.POINTGOAL_WITH_GPS_COMPASS_SENSOR.GOAL_FORMAT = "POLAR"
        config.TASK_CONFIG.TASK.POINTGOAL_WITH_GPS_COMPASS_SENSOR.DIMENSIONALITY = 2
        config.TASK_CONFIG.TASK.GOAL_SENSOR_UUID = "pointgoal_with_gps_compass"
    elif waveform == "both":  # waveform for WavJEPA plus the upstream spectrogram
        config.TASK_CONFIG.TASK.SENSORS = ["SPECTROGRAM_SENSOR", "AUDIOGOAL_SENSOR"]
        config.TASK_CONFIG.TASK.GOAL_SENSOR_UUID = "audiogoal"
    elif waveform:
        config.TASK_CONFIG.TASK.SENSORS = ["AUDIOGOAL_SENSOR"]
        config.TASK_CONFIG.TASK.GOAL_SENSOR_UUID = "audiogoal"
    config.freeze()
    return config


# Stage-C combinations (docs/research-plan.md): per-direction winners on validation,
# merged without other changes. Entropy 0.10 is the training winner (3-seed paired gain);
# both audio candidates are combined because their 3-seed screens finish at the same time.
SCHEMES["cmb_tok_ent10"] = (False, True, False, False)
EXTRAS["cmb_tok_ent10"] = {**EXTRAS["aud_tokens"], **EXTRAS["ppo_ent10"]}
SCHEMES["cmb_gram_ent10"] = (False, True, False, False)
EXTRAS["cmb_gram_ent10"] = {**EXTRAS["aud_gram"], **EXTRAS["ppo_ent10"]}
SCHEMES["cmb_dino_tok_ent10"] = (True, True, False, False)
EXTRAS["cmb_dino_tok_ent10"] = {**EXTRAS["vis_dino_patch"], **EXTRAS["aud_tokens"], **EXTRAS["ppo_ent10"]}


# Sound-generalisation probe (2026-12-01 bottleneck analysis): per-episode source gain,
# uniform in +-12 dB, during training only, on the plain baseline recipe.
SCHEMES["aug_gain12"] = (False, False, False, False)
EXTRAS["aug_gain12"] = {"gain_aug_db": 12.0}


# Source-invariant interaural cues (2026-12-02 probes): the binaural waveform is reduced to
# per-band ILD, ILD std, interaural coherence and IPD (study.features.BinauralCues).
# aud_binaural replaces the spectrogram CNN with an MLP on these cues; aud_cnn_binaural keeps
# the CNN and adds the cues. Training recipe otherwise identical to the baseline.
SCHEMES["aud_binaural"] = (False, False, False, False)
EXTRAS["aud_binaural"] = {"audio_binaural": True}
SCHEMES["aud_cnn_binaural"] = (False, False, False, False)
EXTRAS["aud_cnn_binaural"] = {"audio_binaural": True, "binaural_with_cnn": True}


# 2026-12-02 follow-ups on aud_binaural. Remaining failures are far from the goal on long
# episodes, where only the step-to-step loudness change (a source-invariant gradient) helps:
# aud_bin_level adds the per-ear broadband log level; aud_bin_level_gain also randomises the
# source gain per training episode so that only level *changes* stay informative.
# Ablations drop one cue group each.
SCHEMES["aud_bin_level"] = (False, False, False, False)
EXTRAS["aud_bin_level"] = {"audio_binaural": True, "binaural_level": True}
SCHEMES["aud_bin_level_gain"] = (False, False, False, False)
EXTRAS["aud_bin_level_gain"] = {"audio_binaural": True, "binaural_level": True, "gain_aug_db": 12.0}
SCHEMES["aud_bin_no_ic"] = (False, False, False, False)
EXTRAS["aud_bin_no_ic"] = {"audio_binaural": True, "binaural_groups": ["ild", "ild_std", "ipd"]}
SCHEMES["aud_bin_no_ipd"] = (False, False, False, False)
EXTRAS["aud_bin_no_ipd"] = {"audio_binaural": True, "binaural_groups": ["ild", "ild_std", "ic"]}
SCHEMES["aud_bin_no_ild"] = (False, False, False, False)
EXTRAS["aud_bin_no_ild"] = {"audio_binaural": True, "binaural_groups": ["ic", "ipd"]}


# 2026-12-02: with hearing fixed by binaural cues, the remaining failures are navigation
# failures on episodes whose path bends around walls (path/euclid > 1.6). Re-test the
# proposal's vision and memory upgrades on top of the binaural audio (bottleneck shift).
SCHEMES["bin_dino"] = (True, False, False, False)
EXTRAS["bin_dino"] = {"audio_binaural": True, "vision_mode": "patch", "vision_res": 126}
SCHEMES["bin_gru2"] = (False, False, False, False)
EXTRAS["bin_gru2"] = {"audio_binaural": True, "gru_layers": 2}
SCHEMES["bin_gtrxl"] = (False, False, True, False)
EXTRAS["bin_gtrxl"] = {"audio_binaural": True, "tf_gated": True, "lr_warmup_updates": 100}

# Navigation ceiling: same RGB-D CNN / GRU / PPO agent given the true goal vector
# (GPS+compass, polar) instead of audio. Its SPL bounds what perfect hearing could reach.
SCHEMES["pointgoal_nav"] = (False, False, False, False)
EXTRAS["pointgoal_nav"] = {"pointgoal": True}


# Learned replacement for the hand-designed binaural cues (2026-12-03): a small CNN on a
# phase-preserving time-frequency input, trained offline with geometry heads (and optionally
# InfoNCE across sounds) on training scenes and training sounds only (study/repr_train.py),
# then frozen; the RL agent sees its 128-d embedding through an MLP.
SCHEMES["aud_learned"] = (False, False, False, False)
EXTRAS["aud_learned"] = {"audio_learned": "repr-tfcnn-nocontrast-f4600dd"}
SCHEMES["aud_learned_contrast"] = (False, False, False, False)
EXTRAS["aud_learned_contrast"] = {"audio_learned": "repr-tfcnn-contrast-f4600dd"}
# Learned encoder on the interaural-difference input (study/repr_train.py --input diff):
# the source spectrum cancels by construction, everything else is learned.
SCHEMES["aud_learned_diff"] = (False, False, False, False)
EXTRAS["aud_learned_diff"] = {"audio_learned": "repr-tfcnn-diff-nocontrast-85f7201"}
SCHEMES["aud_learned_diff_contrast"] = (False, False, False, False)
EXTRAS["aud_learned_diff_contrast"] = {"audio_learned": "repr-tfcnn-diff-contrast-85f7201"}
# Same tf-CNN (full input), first pretrained on broad binaural data that shares nothing with the
# task (Nat-HEAR ESC-50: 50 environmental sound classes rendered in Matterport rooms, 3D direction
# regression, study/repr_pretrain.py), then fine-tuned like aud_learned_contrast (repr_train --init).
SCHEMES["aud_learned_nathear"] = (False, False, False, False)
EXTRAS["aud_learned_nathear"] = {"audio_learned": "repr-tfcnn-nathear-all-contrast-e5e0968"}


# Spatial memory (2026-12-03 bottleneck analysis: remaining loss = looping/timeouts, detours,
# far wrong stops; greedy decoding halves SPL). Egocentric map of visited cells, blocked moves
# and the audio level heard at each visited cell, built from the agent's own motion
# (study.spatial_map) and read by a small CNN; otherwise identical to the control.
SCHEMES["bin_map"] = (False, False, False, False)
EXTRAS["bin_map"] = {**EXTRAS["aud_binaural"], "spatial_map": True}
SCHEMES["bin_gru2_map"] = (False, False, False, False)
EXTRAS["bin_gru2_map"] = {**EXTRAS["bin_gru2"], "spatial_map": True}

# Most source-invariant learned encoder (runs/diag-identity-v2: same-pose/different-sound
# embedding change 0.025 of total variance vs 0.12 for the interaural-ratio proxy of the
# handcrafted cues): Nat-HEAR pretraining + task fine-tuning with an invariance loss (w=10).
SCHEMES["aud_learned_inv"] = (False, False, False, False)
EXTRAS["aud_learned_inv"] = {"audio_learned": "repr-tfcnn-nathear-inv10-22a8dd4"}

# Next bottleneck after the visit/bump map (2026-12-04: bin_gru2_map unheard 82.7, failures
# 3.5%; 15 of the remaining ~17 SPL points are detours inside successful episodes; even the
# exact-goal PointGoal agent reaches only 0.85 path efficiency without knowing the walls):
# add walls and floor seen in the depth image to the same map.
SCHEMES["bin_gru2_mapd"] = (False, False, False, False)
EXTRAS["bin_gru2_mapd"] = {**EXTRAS["bin_gru2"], "spatial_map": "depth"}


def dataset_of(variant):
    """'mp3d' for the MP3D replication variants (mp3d_<replica variant>), else 'replica'."""
    return extras(variant).get("dataset", "replica")


# MP3D replication (2026-12-04): the three key Replica configurations, unchanged, on the
# official SoundSpaces MP3D task and splits (train_multiple, val_multiple_unheard,
# test_multiple / test_multiple_unheard). Designs were frozen on Replica; nothing is tuned here.
for _name in ("baseline", "aud_binaural", "bin_gru2_map"):
    SCHEMES[f"mp3d_{_name}"] = SCHEMES[_name]
    EXTRAS[f"mp3d_{_name}"] = {**EXTRAS.get(_name, {}), "dataset": "mp3d"}


# Single-sound (telephone) task, the literature's "Heard" setting (2026-12-05 calibration: the
# released AV-Nav heard.pth scores 77.9 / 54.6 SPL on Replica / MP3D test_telephone vs 74.4 /
# 54.3 published, and ~1-2 on multi-sound heard). Train train_telephone, validate val_telephone,
# test test_telephone; architectures unchanged.
for _name in ("baseline", "bin_gru2_map"):
    for _prefix, _ds in (("tel_", "replica"), ("mp3d_tel_", "mp3d")):
        SCHEMES[f"{_prefix}{_name}"] = SCHEMES[_name]
        EXTRAS[f"{_prefix}{_name}"] = {**EXTRAS.get(_name, {}), "dataset": _ds,
                                       "train_split": "train_telephone", "val_split": "val_telephone"}


# Heard (telephone) setting with a single known sound, the absolute level and spectrum are
# reliable distance cues that the interaural ratios deliberately drop (2M-step validation:
# tel_baseline 66.7 vs tel_bin_gru2_map 61.2 on Replica). The literature trains separate
# heard / unheard models, so the heard model may keep the spectrogram CNN alongside the cues.
for _prefix, _ds in (("tel_", "replica"), ("mp3d_tel_", "mp3d")):
    SCHEMES[f"{_prefix}cnnbin_gru2_map"] = (False, False, False, False)
    EXTRAS[f"{_prefix}cnnbin_gru2_map"] = {"audio_binaural": True, "binaural_with_cnn": True,
                                            "gru_layers": 2, "spatial_map": True, "dataset": _ds,
                                            "train_split": "train_telephone", "val_split": "val_telephone"}


# Sharper policies for the upstream protocol (sampled actions at T=1): on MP3D the T=1 path
# efficiency is 0.68 vs 0.83 at the validation-selected T=0.3 (2026-12-06), i.e. sampling noise.
# A lower PPO entropy coefficient (upstream 0.20) makes the trained policy itself less random.
for _ent, _tag in ((0.10, "ent10"), (0.05, "ent05")):
    SCHEMES[f"bin_gru2_map_{_tag}"] = SCHEMES["bin_gru2_map"]
    EXTRAS[f"bin_gru2_map_{_tag}"] = {**EXTRAS["bin_gru2_map"], "entropy_coef": _ent}
    SCHEMES[f"mp3d_bin_gru2_map_{_tag}"] = SCHEMES["mp3d_bin_gru2_map"]
    EXTRAS[f"mp3d_bin_gru2_map_{_tag}"] = {**EXTRAS["mp3d_bin_gru2_map"], "entropy_coef": _ent}


# Heard (telephone) push: the hybrid cnnbin_gru2_map led at 2M steps (Replica val 75.5 vs 66.7
# baseline), and entropy 0.10 lifted 1M-step T=1 validation on both datasets (+5 Replica, +15
# MP3D). Combine them for the literature's Heard setting.
for _prefix in ("tel_", "mp3d_tel_"):
    SCHEMES[f"{_prefix}cnnbin_gru2_map_ent10"] = SCHEMES[f"{_prefix}cnnbin_gru2_map"]
    EXTRAS[f"{_prefix}cnnbin_gru2_map_ent10"] = {**EXTRAS[f"{_prefix}cnnbin_gru2_map"], "entropy_coef": 0.10}


# Entropy 0.05 for the telephone hybrid: at T=1 the telephone map model reaches higher success
# than the baseline (94.7 vs 93.1) but lower SPL (71.2 vs 74.5), i.e. sampling detours; MP3D
# multi-sound 1M validation favoured 0.05 over 0.10 (55.0 vs 48.6). Completes the entropy axis.
for _prefix in ("tel_", "mp3d_tel_"):
    SCHEMES[f"{_prefix}cnnbin_gru2_map_ent05"] = SCHEMES[f"{_prefix}cnnbin_gru2_map"]
    EXTRAS[f"{_prefix}cnnbin_gru2_map_ent05"] = {**EXTRAS[f"{_prefix}cnnbin_gru2_map"], "entropy_coef": 0.05}


# MP3D validation at 2M steps rises monotonically as the entropy coefficient falls
# (0.20: 43.0, 0.10: 53.3, 0.05: 57.8, 3 seeds, T=1): test 0.02 to locate the optimum.
SCHEMES["mp3d_bin_gru2_map_ent02"] = SCHEMES["mp3d_bin_gru2_map"]
EXTRAS["mp3d_bin_gru2_map_ent02"] = {**EXTRAS["mp3d_bin_gru2_map"], "entropy_coef": 0.02}


# 5M validation keeps rising as entropy falls (MP3D multi-sound 47.3 / 55.2 / 59.7 / 62.0 for
# 0.20 / 0.10 / 0.05 / 0.02; MP3D telephone hybrid 4M: 0.10 62.7 < 0.05 66.6): extend the axis.
SCHEMES["mp3d_bin_gru2_map_ent01"] = SCHEMES["mp3d_bin_gru2_map"]
EXTRAS["mp3d_bin_gru2_map_ent01"] = {**EXTRAS["mp3d_bin_gru2_map"], "entropy_coef": 0.01}
SCHEMES["mp3d_tel_cnnbin_gru2_map_ent02"] = SCHEMES["mp3d_tel_cnnbin_gru2_map"]
EXTRAS["mp3d_tel_cnnbin_gru2_map_ent02"] = {**EXTRAS["mp3d_tel_cnnbin_gru2_map"], "entropy_coef": 0.02}


# MP3D failure analysis (2026-12-06, test at T=1, 3 seeds): failures are almost all 500-step
# timeouts (telephone hybrid ent05 19.3% timeout vs 0.4% wrong stops; multi-sound ent02 unheard
# 18.9% vs 0.2%), concentrated on routes with geodesic > 20 m (success 64% / 67% vs >= 98% below
# 20 m), and timed-out agents end a median 44 m (geodesic) from the goal: they get lost. The
# 31 x 31 map at the 1 m MP3D grid covers only +-15 m, so on long routes the agent loses the
# record of where it has been. "wide" = the same map with 63 x 63 cells (+-31 m); all else equal.
SCHEMES["mp3d_tel_cnnbin_gru2_mapw_ent05"] = SCHEMES["mp3d_tel_cnnbin_gru2_map_ent05"]
EXTRAS["mp3d_tel_cnnbin_gru2_mapw_ent05"] = {**EXTRAS["mp3d_tel_cnnbin_gru2_map_ent05"], "spatial_map": "wide"}
SCHEMES["mp3d_bin_gru2_mapw_ent02"] = SCHEMES["mp3d_bin_gru2_map_ent02"]
EXTRAS["mp3d_bin_gru2_mapw_ent02"] = {**EXTRAS["mp3d_bin_gru2_map_ent02"], "spatial_map": "wide"}


# Bend analysis (2026-12-06, MP3D test at T=1): success is 97% / 93% on long (> 20 m) straight
# routes but 24% / 32% on long routes whose geodesic is > 1.8x the straight-line distance: the
# sound arrives around walls and the agent needs the walls to plan a detour. Depth map channels
# (obstacle / free, study.spatial_map) on top of the val-selected entropy 0.02; the floor-height
# assumption holds on MP3D (floor 1.25 m below the camera vs 1.19 m on Replica, same method;
# study/check_depth_floor.py), well inside the floor / obstacle bands.
SCHEMES["mp3d_tel_cnnbin_gru2_mapd_ent02"] = SCHEMES["mp3d_tel_cnnbin_gru2_map_ent02"]
EXTRAS["mp3d_tel_cnnbin_gru2_mapd_ent02"] = {**EXTRAS["mp3d_tel_cnnbin_gru2_map_ent02"], "spatial_map": "depth"}
SCHEMES["mp3d_bin_gru2_mapd_ent02"] = SCHEMES["mp3d_bin_gru2_map_ent02"]
EXTRAS["mp3d_bin_gru2_mapd_ent02"] = {**EXTRAS["mp3d_bin_gru2_map_ent02"], "spatial_map": "depth"}


# Scene time proportional to episode count (2026-12-07 analysis): habitat's iterator gives
# every scene ~1e4 steps per visit regardless of size, so on MP3D >20 m routes get ~13% of
# training time (43% of training episodes, 52% of test_telephone) and long bent routes ~2.7%
# (8.1% / 16.2%), where the failures concentrate. study.worker.EpisodeWeightedSceneIterator
# draws each next scene with probability proportional to its episode count. Paired against
# the val-selected recipes; uses training-set episode counts only.
for _base in ("mp3d_tel_cnnbin_gru2_map_ent02", "mp3d_bin_gru2_map_ent02"):
    SCHEMES[_base + "_sw"] = SCHEMES[_base]
    EXTRAS[_base + "_sw"] = {**EXTRAS[_base], "scene_weighting": "episodes"}


# Novelty bonus (2026-12-07 trace analysis, test T=1, mp3d_bin_gru2_map_ent02-101): failed long
# routes end as far from the goal as they started (median 49 vs 48 m), visit ~54 cells in 500
# steps, stand still 69% of steps and move into already visited cells 64% of the time: the agent
# is stuck circling near the start although the map shows its visits. Training-only reward
# +0.2 the first time an episode reaches a navigation node (1/5 of the reward for 1 m of
# geodesic progress; ~50 new nodes per episode ~ the success reward). Evaluation unchanged.
for _base in ("mp3d_tel_cnnbin_gru2_map_ent02", "mp3d_bin_gru2_map_ent02"):
    SCHEMES[_base + "_nov"] = SCHEMES[_base]
    EXTRAS[_base + "_nov"] = {**EXTRAS[_base], "novelty_bonus": 0.2}


# Waypoint actions executed by a planner on the agent's own map (2026-12-07, study.waypoints):
# trace analysis shows failed long routes circling near the start; heard-task leaders (AV-WaN)
# choose waypoints and let a shortest-path planner walk there. 9 x 9 egocentric waypoint grid
# (centre = STOP) on the depth map variants (obstacle cells inform the planner). Recipes
# otherwise identical to the val-selected depth-map variants.
for _base in ("mp3d_tel_cnnbin_gru2_mapd_ent02", "mp3d_bin_gru2_mapd_ent02"):
    SCHEMES[_base + "_wp"] = SCHEMES[_base]
    EXTRAS[_base + "_wp"] = {**EXTRAS[_base], "waypoints": 9}

# Same waypoint recipe on Replica telephone (heard gap 82.1 vs 89.2 published): depth map,
# entropy 0.02, 9 x 9 waypoints, identical to mp3d_tel_cnnbin_gru2_mapd_ent02_wp. Control:
# tel_cnnbin_gru2_map (the val-selected Replica heard model).
SCHEMES["tel_cnnbin_gru2_mapd_ent02_wp"] = SCHEMES["tel_cnnbin_gru2_map"]
EXTRAS["tel_cnnbin_gru2_mapd_ent02_wp"] = {**EXTRAS["tel_cnnbin_gru2_map"], "spatial_map": "depth",
                                           "entropy_coef": 0.02, "waypoints": 9}


# Waypoint runs v2 (2026-12-07 16:50): the first waypoint runs (*_wp) learned far slower than
# the reactive policy (training success 3-10% after 100-130k decisions vs 78-85% at the same
# update count). The AV-WaN implementation differs in two ways that matter for exploration:
# it masks waypoints on cells its map shows as obstacles, and executes at most 10 low-level
# steps per waypoint (PREDICTION_INTERVAL); it also trains 10000 updates (7.5M decisions).
# *_wpm: mask + max 10 low-level steps, heard (telephone) task on both datasets.
for _base, _src in (("mp3d_tel_cnnbin_gru2_mapd_ent02", "mp3d_tel_cnnbin_gru2_mapd_ent02_wp"),
                    ("tel_cnnbin_gru2_mapd_ent02", "tel_cnnbin_gru2_mapd_ent02_wp")):
    SCHEMES[_base + "_wpm"] = SCHEMES[_src]
    EXTRAS[_base + "_wpm"] = {**EXTRAS[_src], "waypoints": {"side": 9, "mask": True, "max_low": 10}}


# Waypoint runs v3 (2026-12-07 18:40): *_wpm still learns slowly from scratch (training success
# 1-6% after 140k decisions). *_wpmi = *_wpm plus a warm start: all network weights (audio,
# vision and map encoders, GRU) are loaded from the trained reactive depth-map policy of the
# same seed (its val-selected best.pth); only the 81-way waypoint head and the critic start
# fresh. The policy then only has to learn how to turn what it already perceives into waypoints.
_RUNS = "/gpfs/scratch/th3482/projects/soundspaces_avnav/runs"
SCHEMES["mp3d_tel_cnnbin_gru2_mapd_ent02_wpmi"] = SCHEMES["mp3d_tel_cnnbin_gru2_mapd_ent02_wpm"]
EXTRAS["mp3d_tel_cnnbin_gru2_mapd_ent02_wpmi"] = {
    **EXTRAS["mp3d_tel_cnnbin_gru2_mapd_ent02_wpm"],
    "init_from": _RUNS + "/tel-5m-v2/mp3d_tel_cnnbin_gru2_mapd_ent02-{seed}/best.pth"}
SCHEMES["mp3d_bin_gru2_mapd_ent02_wpmi"] = SCHEMES["mp3d_bin_gru2_mapd_ent02_wp"]
EXTRAS["mp3d_bin_gru2_mapd_ent02_wpmi"] = {
    **EXTRAS["mp3d_bin_gru2_mapd_ent02_wp"], "waypoints": {"side": 9, "mask": True, "max_low": 10},
    "init_from": _RUNS + "/mp3d-5m-v1/mp3d_bin_gru2_mapd_ent02-{seed}/best.pth"}

# Waypoint runs v4 (2026-12-08 00:45). Oracle-waypoint diagnostic (study.evaluate
# --oracle-waypoints, validation): with the mask + 10 low-level steps executor of *_wpm/*_wpmi
# even privileged waypoint choice reaches only SPL 49.9 / SR 63.4 (failures hover 1-2 m from a
# goal cell the depth mask excludes); without the mask, 20 steps: SPL 80.6 / SR 100 (long bent
# routes 70.7 vs 27.0 for the reactive policy). *_wpi = warm start (as *_wpmi) + the unmasked
# executor of *_wp (20 steps); *_wpni = the same with at most 10 low-level steps per waypoint.
for _base, _src in (("mp3d_tel_cnnbin_gru2_mapd_ent02", "tel-5m-v2"), ("mp3d_bin_gru2_mapd_ent02", "mp3d-5m-v1")):
    _init = _RUNS + "/" + _src + "/" + _base + "-{seed}/best.pth"
    SCHEMES[_base + "_wpi"] = SCHEMES[_base + "_wp"]
    EXTRAS[_base + "_wpi"] = {**EXTRAS[_base + "_wp"], "init_from": _init}
    SCHEMES[_base + "_wpni"] = SCHEMES[_base + "_wp"]
    EXTRAS[_base + "_wpni"] = {**EXTRAS[_base + "_wp"], "waypoints": {"side": 9, "mask": False, "max_low": 10},
                               "init_from": _init}


# Waypoint runs v5 (2026-12-08 03:10): hybrid action space. v4 (*_wpni) val at 200k decisions:
# half the failures stop 1 m from the goal (final approach not learned) while the reactive policy
# handles the approach well. *_wph = 81 waypoints (centre = STOP) + MOVE_FORWARD / TURN_LEFT /
# TURN_RIGHT as single steps, unmasked 10-step executor. Warm start from the same-seed reactive
# policy including its action head (STOP -> centre, the three moves -> the primitive actions) and
# critic; the 80 waypoint logits start with bias init_head.waypoint_bias (small total probability),
# so training starts from the reactive policy and learns where waypoints pay off.
# waypoint_bias -4.0: chosen (validation only) for ~5% initial waypoint probability; measured from
# the six source policies' raw head outputs at T=1 on 30 validation episodes each (evaluate
# --save-logits, runs/diag-decoding-v1/calib-wph-c26a4e0): mean mass 4.7-7.4% (b -3: 11-17%, -5: 2-3%).
for _base, _src in (("mp3d_tel_cnnbin_gru2_mapd_ent02", "tel-5m-v2"), ("mp3d_bin_gru2_mapd_ent02", "mp3d-5m-v1")):
    SCHEMES[_base + "_wph"] = SCHEMES[_base + "_wp"]
    EXTRAS[_base + "_wph"] = {**EXTRAS[_base + "_wp"],
                              "waypoints": {"side": 9, "mask": False, "max_low": 10, "primitives": True},
                              "init_from": _RUNS + "/" + _src + "/" + _base + "-{seed}/best.pth",
                              "init_head": {"waypoint_bias": -4.0}}


# Waypoint runs v6 (2026-12-08 04:50): v5 (*_wph) tel-101 validation at 200k decisions kept success
# (89.0 vs source 87.4) but SPL fell from 70.3 to 40.5 while entropy rose 0.7 -> 1.8: waypoint use
# grew although it lengthens paths. Two causes in the objective: (1) gamma applied per decision,
# so a waypoint (up to 10 low steps) reaches the success reward with less discounting than the
# same path in single moves; (2) the entropy bonus over 84 actions pulls probability onto the 80
# waypoints. *_whs: semi-Markov discounting (gamma per low step, study.waypoints SMDP) and entropy
# 0.005; otherwise as *_wph (same warm start and initial waypoint bias).
for _base in ("mp3d_tel_cnnbin_gru2_mapd_ent02", "mp3d_bin_gru2_mapd_ent02"):
    SCHEMES[_base + "_whs"] = SCHEMES[_base + "_wph"]
    EXTRAS[_base + "_whs"] = {**EXTRAS[_base + "_wph"],
                              "waypoints": {**EXTRAS[_base + "_wph"]["waypoints"], "smdp": True},
                              "entropy_coef": 0.005}


# Control for waypoint v6 (2026-12-08 09:05): v6 (*_whs) beat its source on MP3D heard test
# (+1.4 to +1.8 per seed) while using waypoints in <1% of decisions, so the gain may come from the
# extra 1M PPO steps at entropy 0.005 rather than from waypoints. *_ft005: the same source
# policy continued whole (all weights incl. head and critic, same 4 actions) for 1M steps at
# entropy 0.005, otherwise identical to the source configuration.
for _base, _src in (("mp3d_tel_cnnbin_gru2_mapd_ent02", "tel-5m-v2"), ("mp3d_bin_gru2_mapd_ent02", "mp3d-5m-v1")):
    SCHEMES[_base + "_ft005"] = SCHEMES[_base]
    EXTRAS[_base + "_ft005"] = {**EXTRAS[_base], "entropy_coef": 0.005, "init_full": True,
                                "init_from": _RUNS + "/" + _src + "/" + _base + "-{seed}/best.pth"}


# Waypoint runs v7 (2026-12-08 16:20): learn the waypoint CHOICE by imitation. With privileged
# waypoint choice the executor reaches 80.9 validation SPL (oracle diagnostic) but RL-trained
# waypoint choice stays at 30-37 (v4) and the hybrid (v6) stops using waypoints. *_wpd: waypoint
# actions (unmasked, 10-step executor), network warm-started from the same-seed reactive policy
# (head fresh), trained only by actor-only DAgger on the privileged waypoint labels
# (study.waypoints.oracle_waypoint, closed loop: labels for the states the agent visits); the
# expert's share of control decays linearly from 1 to 0 over the run, so late data come from the
# policy's own states. No PPO; evaluation never uses the oracle.
for _base, _src in (("mp3d_tel_cnnbin_gru2_mapd_ent02", "tel-5m-v2"), ("mp3d_bin_gru2_mapd_ent02", "mp3d-5m-v1")):
    SCHEMES[_base + "_wpd"] = (*SCHEMES[_base + "_wp"][:3], True)
    EXTRAS[_base + "_wpd"] = {**EXTRAS[_base + "_wp"],
                              "waypoints": {"side": 9, "mask": False, "max_low": 10},
                              "init_from": _RUNS + "/" + _src + "/" + _base + "-{seed}/best.pth",
                              "dagger": True, "bc_fraction": 1.0, "bc_epochs": 4, "bc_critic": False}


# Auxiliary goal prediction (2026-12-09). MP3D failures are 500-step timeouts on long routes
# (geodesic > 20 m: SR 64-67% vs >= 98% below; timed-out agents end a median 44 m from the
# source), i.e. the agent loses the source at long range; waypoints, a novelty bonus and wider
# or depth maps did not fix it. Here the policy's recurrent features must also predict where the
# source is: a linear head regresses (log(1 + distance), cos, sin of the bearing) from the
# privileged pointgoal sensor, training environments only (study.train.AuxPPO); the policy never
# sees the label and evaluation is unchanged. Loss weight screened at 0.1 and 1.0, chosen on
# validation; otherwise identical to the control mp3d_bin_gru2_map_ent02 (5M steps).
for _w, _tag in ((0.1, "aux01"), (1.0, "aux1")):
    SCHEMES[f"mp3d_bin_gru2_map_ent02_{_tag}"] = SCHEMES["mp3d_bin_gru2_map_ent02"]
    EXTRAS[f"mp3d_bin_gru2_map_ent02_{_tag}"] = {**EXTRAS["mp3d_bin_gru2_map_ent02"], "aux_goal": _w}

# Replica counterpart of mp3d_bin_gru2_map_ent02_aux1 (2026-12-09): the localise-then-plan agent
# (study.localise, evaluate --planner belief) needs the aux goal head. Identical to the Replica
# "Ours" control bin_gru2_map (entropy 0.20, 5M steps) plus the aux goal loss at weight 1.0 (the
# weight whose head the MP3D belief agent uses).
SCHEMES["bin_gru2_map_aux1"] = SCHEMES["bin_gru2_map"]
EXTRAS["bin_gru2_map_aux1"] = {**EXTRAS["bin_gru2_map"], "aux_goal": 1.0}


# Heard (telephone) localise-then-plan (2026-12-09): the multi-sound aux models score 79.7 / 77.4 on
# test_telephone (Replica / MP3D) and on Replica fail by early STOPs because their aux head reads
# distance from loudness and predicts about half the telephone's true distance. The literature trains
# heard models on the telephone, so: the validation-selected telephone policies (Replica
# tel_cnnbin_gru2_map, MP3D mp3d_tel_cnnbin_gru2_map_ent02) plus the aux goal loss at weight 1.0,
# otherwise unchanged (train_telephone, val_telephone, 5M steps).
for _base in ("tel_cnnbin_gru2_map", "mp3d_tel_cnnbin_gru2_map_ent02"):
    SCHEMES[f"{_base}_aux1"] = SCHEMES[_base]
    EXTRAS[f"{_base}_aux1"] = {**EXTRAS[_base], "aux_goal": 1.0}
