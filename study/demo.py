"""Render synchronized Replica episodes with separate binaural audio tracks."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np
import torch
from habitat.datasets import make_dataset
from PIL import Image, ImageDraw, ImageFont
from scipy.io import wavfile

from ss_baselines.common.environments import AudioNavRLEnv
from study.configuration import SCHEMES, replica_config
from study.evaluate import configure_runtime, initial_state, load_policy
from study.features import FrozenFeatures
from study.policy import make_policy


RATE = 44100
FPS = 4
COLORS = ((65, 148, 223), (59, 192, 161))


def choose_episodes(baseline, combined):
    def rows(root):
        data = json.loads((root / "test-unheard/metrics.json").read_text())
        return {(r["scene"], str(r["episode"])): r for r in data["episodes"]}

    base, mix = rows(baseline), rows(combined)
    common = base.keys() & mix.keys()
    preferred = {key for key in common if max(base[key]["steps"], mix[key]["steps"]) <= 100}
    keys = preferred or common
    if not keys:
        raise ValueError("No matched demo episodes")
    first = max(sorted(keys), key=lambda key: mix[key]["spl"] - base[key]["spl"])
    remaining = keys - {first}
    if not remaining:
        return [first]
    second = min(sorted(remaining), key=lambda key: mix[key]["spl"] - base[key]["spl"])
    return [first, second]


def rollout(run, variant, key, cache, split, out, device):
    vision, audio, memory, _ = SCHEMES[variant]
    config = replica_config(out, cache, "test_paired_unheard", split_path=split,
                            workers=1, waveform=audio, seed=2027)
    config.defrost()
    config.TASK_CONFIG.TASK.SENSORS = ["SPECTROGRAM_SENSOR", "AUDIOGOAL_SENSOR"]
    config.freeze()
    dataset = make_dataset("AudioNav", config=config.TASK_CONFIG.DATASET)
    dataset.episodes = [e for e in dataset.episodes
                        if (Path(e.scene_id).parts[-3], str(e.episode_id)) == key]
    if len(dataset.episodes) != 1:
        raise ValueError(f"Could not uniquely select demo episode {key}")
    env = AudioNavRLEnv(config, dataset)
    env.seed(2027)
    try:
        features = FrozenFeatures(device, vision=vision, audio=audio)
        policy = make_policy(features.observation_space(env.observation_space),
                             env.action_space, config.RL.PPO.hidden_size,
                             vision=vision, audio=audio, memory=memory).to(device).eval()
        load_policy(policy, run / "best.pth")
        state, previous, mask = initial_state(policy, 1, device)
        sim = env.habitat_env.sim
        observations = env.reset()
        frames, paths, audio_frames = [], [], []
        goal = np.asarray(env.habitat_env.current_episode.goals[0].position)
        graph = np.stack([n["point"] for _, n in sim.graph.nodes(data=True)])
        for _ in range(config.TASK_CONFIG.ENVIRONMENT.MAX_EPISODE_STEPS):
            frames.append(np.array(observations["rgb"], copy=True))
            paths.append(np.array(sim.get_agent_state().position, copy=True))
            audio_frames.append(np.asarray(observations["audiogoal"])[:, : RATE // FPS].T.copy())
            _, action, _, state = policy.act(features([observations]), state, previous,
                                             mask, deterministic=True)
            observations, _, done, info = env.step(action=int(action.item()))
            previous = action
            mask.fill_(1.0)
            if done:
                frames.append(np.array(observations["rgb"], copy=True))
                paths.append(np.array(sim.get_agent_state().position, copy=True))
                return frames, np.stack(paths), audio_frames, goal, graph, info
        raise RuntimeError("Demo failed to terminate at the configured episode limit")
    finally:
        env.close()


def render_frame(rollouts, index, key):
    canvas = Image.new("RGB", (1360, 460), (17, 24, 37))
    draw = ImageDraw.Draw(canvas)
    title = ImageFont.truetype("DejaVuSans.ttf", 24)
    small = ImageFont.truetype("DejaVuSans.ttf", 18)
    draw.text((24, 10), f"Replica   |   {key[0]}   |   Unheard sound   |   Step {index}", font=title)
    draw.text((1000, 15), "Stereo tracks by policy", font=small, fill=(182, 200, 217))
    for panel, (name, inputs, color) in enumerate(zip(("Baseline", "Combined"), rollouts, COLORS)):
        images, path, _, goal, graph, metrics = inputs
        offset = 24 + panel * 674
        graph_xy = graph[:, (0, 2)]
        center = (graph_xy.max(0) + graph_xy.min(0)) / 2
        scale = 260 / max(0.01, np.ptp(graph_xy, axis=0).max())
        i = min(index, len(images) - 1)
        canvas.paste(Image.fromarray(images[i].astype(np.uint8)).resize((320, 320)),
                     (offset, 86))
        draw.text((offset, 50), name, font=title, fill=color)
        draw.text((offset, 420),
                  f"Success {int(metrics['success'])}    SPL {metrics['spl']:.2f}    Actions {len(images) - 1}",
                  font=small, fill=(221, 233, 246))
        map_center = np.array([offset + 481, 246])
        draw.rounded_rectangle((offset + 330, 86, offset + 632, 406), radius=10, fill=(25, 36, 53))
        def point(position):
            return tuple((position - center) * scale + map_center)
        for position in graph_xy:
            x, y = point(position)
            draw.ellipse((x - 1, y - 1, x + 1, y + 1), fill=(78, 101, 126))
        line = [point(p) for p in path[: i + 1, (0, 2)]]
        if len(line) > 1:
            draw.line(line, fill=color, width=3)
        x, y = point(goal[[0, 2]])
        draw.ellipse((x - 7, y - 7, x + 7, y + 7), outline=(255, 205, 83), width=3)
        x, y = line[-1]
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=color)
    return np.asarray(canvas)


def video(segments, output):
    with tempfile.TemporaryDirectory(dir=output.parent) as stage_dir:
        stage = Path(stage_dir)
        audio_chunks = [[], []]
        chunk_size = RATE // FPS
        fade = np.ones((chunk_size, 1), dtype=np.float32)
        fade[:96, 0] = np.linspace(0, 1, 96)
        fade[-96:, 0] = np.linspace(1, 0, 96)
        empty = np.zeros_like(fade, shape=(chunk_size, 2))
        with imageio.get_writer(stage / "video.mp4", fps=FPS, codec="libx264",
                                quality=8, macro_block_size=1) as writer:
            for key, case in segments:
                length = max(len(track[0]) for track in case) + 3 * FPS
                for index in range(length):
                    writer.append_data(render_frame(case, index, key))
                    for side, track in enumerate(case):
                        audio = track[2][index] * fade if index < len(track[2]) else empty
                        audio_chunks[side].append(audio)
        sounds = [np.concatenate(chunks) for chunks in audio_chunks]
        scale = max(0.95, *(float(np.abs(audio).max()) for audio in sounds)) / 0.95
        for side, audio in enumerate(sounds):
            wavfile.write(stage / f"audio{side}.wav", RATE, (audio / scale).astype(np.float32))
        temporary = stage / "demo.mp4"
        subprocess.run([
            imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
            "-i", str(stage / "video.mp4"), "-i", str(stage / "audio0.wav"),
            "-i", str(stage / "audio1.wav"), "-map", "0:v", "-map", "1:a", "-map", "2:a",
            "-c:v", "copy", "-c:a", "aac", "-movflags", "+faststart",
            "-metadata:s:a:0", "handler_name=Baseline binaural",
            "-metadata:s:a:1", "handler_name=Combined binaural", str(temporary),
        ], check=True)
        temporary.rename(output)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--combined", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--split", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    configure_runtime(2027)
    device = torch.device("cuda:0")
    segments = []
    for key in choose_episodes(args.baseline, args.combined):
        case = [rollout(run, variant, key, args.cache, args.split, args.out.parent, device)
                for run, variant in ((args.baseline, "baseline"), (args.combined, "combined"))]
        segments.append((key, case))
    video(segments, args.out)
    print(f"Demo written to {args.out}")


if __name__ == "__main__":
    main()
