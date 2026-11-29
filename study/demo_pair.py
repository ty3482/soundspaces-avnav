"""Render one Replica episode side by side for two (checkpoint, action-selection) settings.

Example: the same baseline checkpoint with greedy (argmax) actions on the left and
sampled actions on the right. Candidate episodes are tried in order until one
satisfies --require (e.g. left times out and right succeeds), so the shown case is
selected by a stated rule, not by hand. Output: 1280x720 MP4 with the right
panel's binaural audio, plus a JSON record of every attempted candidate.
"""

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

RATE, FPS, W, H = 44100, 6, 1280, 720
BG, PANEL, DOT, INK, MUTED = (247, 245, 240), (237, 233, 225), (189, 183, 172), (29, 27, 23), (111, 106, 98)
GOAL = (201, 98, 26)
SIDE_COLORS = ((142, 136, 126), (31, 106, 165))


@torch.no_grad()
def rollout(run, variant, sample, key, cache, split, out, device, seed):
    vision, audio, memory, _ = SCHEMES[variant]
    config = replica_config(out, cache, "test_paired_unheard", split_path=split, workers=1,
                            waveform=audio, seed=seed)
    config.defrost()
    config.TASK_CONFIG.TASK.SENSORS = ["SPECTROGRAM_SENSOR", "AUDIOGOAL_SENSOR"]
    config.freeze()
    dataset = make_dataset("AudioNav", config=config.TASK_CONFIG.DATASET)
    dataset.episodes = [e for e in dataset.episodes
                        if (Path(e.scene_id).parts[-3], str(e.episode_id)) == key]
    assert len(dataset.episodes) == 1, key
    env = AudioNavRLEnv(config, dataset)
    env.seed(seed)
    configure_runtime(seed)
    try:
        features = FrozenFeatures(device, vision=vision, audio=audio)
        policy = make_policy(features.observation_space(env.observation_space), env.action_space,
                             config.RL.PPO.hidden_size, vision=vision, audio=audio,
                             memory=memory).to(device).eval()
        load_policy(policy, run / "best.pth")
        state, previous, mask = initial_state(policy, 1, device)
        sim = env.habitat_env.sim
        obs = env.reset()
        goal = np.asarray(env.habitat_env.current_episode.goals[0].position)
        graph = np.stack([n["point"] for _, n in sim.graph.nodes(data=True)])
        frames, path, sound, actions = [], [], [], []
        while True:
            frames.append(np.array(obs["rgb"], copy=True))
            path.append(np.array(sim.get_agent_state().position, copy=True))
            sound.append(np.asarray(obs["audiogoal"])[:, : RATE // FPS].T.copy())
            _, action, _, state = policy.act(features([obs]), state, previous, mask,
                                             deterministic=not sample)
            actions.append(int(action.item()))
            obs, _, done, info = env.step(action=actions[-1])
            previous = action
            mask.fill_(1.0)
            if done:
                frames.append(np.array(obs["rgb"], copy=True))
                path.append(np.array(sim.get_agent_state().position, copy=True))
                return {"frames": frames, "path": np.stack(path), "sound": sound, "goal": goal,
                        "graph": graph, "actions": actions, "success": float(info["success"]),
                        "spl": float(info["spl"]), "steps": len(actions)}
    finally:
        env.close()


def render(sides, labels, index, shown, font, small):
    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)
    d.text((40, 26), "Same trained agent  ·  same episode  ·  sound never heard in training", font=font, fill=INK)
    d.text((40, 625), "↑ forward    ↺ turn left    ↻ turn right    ■ stop", font=small, fill=MUTED)
    d.text((40, 660), "Greedy: always take the most likely move.   Sampled: draw a move from the policy.",
           font=small, fill=MUTED)
    for p, (side, label, color) in enumerate(zip(sides, labels, SIDE_COLORS)):
        x0 = 40 + p * 620
        n = len(side["frames"])
        i = min(index, n - 1)
        d.text((x0, 84), label, font=font, fill=color)
        canvas.paste(Image.fromarray(side["frames"][i].astype(np.uint8)).resize((290, 290)), (x0, 130))
        d.rounded_rectangle((x0 + 300, 130, x0 + 590, 420), radius=12, fill=PANEL)
        xy = side["graph"][:, (0, 2)]
        c = (xy.max(0) + xy.min(0)) / 2
        s = 250 / max(0.01, np.ptp(xy, axis=0).max())
        mc = np.array([x0 + 445, 275])
        pt = lambda q: tuple((q - c) * s + mc)  # noqa: E731
        for q in xy:
            a, b = pt(q)
            d.ellipse((a - 1.5, b - 1.5, a + 1.5, b + 1.5), fill=DOT)
        line = [pt(q) for q in side["path"][: i + 1, (0, 2)]]
        if len(line) > 1:
            d.line(line, fill=color, width=4)
        a, b = pt(side["goal"][[0, 2]])
        d.ellipse((a - 9, b - 9, a + 9, b + 9), outline=GOAL, width=4)
        a, b = line[-1]
        d.ellipse((a - 6, b - 6, a + 6, b + 6), fill=color)
        if index < n - 1:
            status = f"step {i}"
        elif side["success"]:
            status = f"reached the goal and stopped · {side['steps']} steps"
        elif side["steps"] >= 500:
            status = f"never stops · timeout after {side['steps']} steps"
        else:
            status = f"stopped at the wrong place · {side['steps']} steps"
        d.text((x0, 440), status, font=small, fill=INK if index >= n - 1 else MUTED)
        glyph = {0: "■", 1: "↑", 2: "↺", 3: "↻"}
        recent = side["actions"][max(0, i - 12):i]
        d.text((x0, 530), "last moves  " + " ".join(glyph[a] for a in recent), font=font, fill=color)
        if index >= shown - 1 and n - 1 > shown - 1:
            d.text((x0, 476), f"(clip cut at step {shown - 1}; the episode runs to step {n - 1})",
                   font=small, fill=MUTED)
    return np.asarray(canvas)


def write_video(sides, labels, shown, out):
    font = ImageFont.truetype("DejaVuSans.ttf", 30)
    small = ImageFont.truetype("DejaVuSans.ttf", 22)
    length = shown + 3 * FPS
    chunk = RATE // FPS
    fade = np.ones((chunk, 1), np.float32)
    fade[:96, 0] = np.linspace(0, 1, 96)
    fade[-96:, 0] = np.linspace(1, 0, 96)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        tmp = Path(tmp)
        audio = []
        with imageio.get_writer(tmp / "v.mp4", fps=FPS, codec="libx264", quality=8,
                                macro_block_size=1) as w:
            for k in range(length):
                # During the clip both panels advance together; the closing card shows each
                # episode's final state (full path and outcome).
                w.append_data(render(sides, labels, k if k < shown else 10 ** 6, shown, font, small))
                snd = sides[1]["sound"]
                audio.append(snd[k] * fade if k < len(snd) and k < shown else np.zeros((chunk, 2), np.float32))
        a = np.concatenate(audio)
        a = a / max(0.95, float(np.abs(a).max())) * 0.95
        wavfile.write(tmp / "a.wav", RATE, a.astype(np.float32))
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
                        "-i", str(tmp / "v.mp4"), "-i", str(tmp / "a.wav"), "-c:v", "copy",
                        "-c:a", "aac", "-movflags", "+faststart", str(out)], check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--left", required=True, help="run_dir:variant:greedy|sampled")
    ap.add_argument("--right", required=True)
    ap.add_argument("--labels", default="Greedy actions (argmax)|Sampled actions (as in training)")
    ap.add_argument("--candidates", required=True, type=Path, help="JSON list of [scene, episode]")
    ap.add_argument("--require", default="left_timeout_right_success")
    ap.add_argument("--max-right-steps", type=int, default=60)
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--split", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    specs = []
    for s in (args.left, args.right):
        run, variant, mode = s.rsplit(":", 2)
        specs.append((Path(run), variant, mode == "sampled"))
    log = []
    for scene, episode in json.load(open(args.candidates)):
        key = (scene, str(episode))
        sides = [rollout(r, v, smp, key, args.cache, args.split, args.out.parent, device, args.seed)
                 for r, v, smp in specs]
        ok = (sides[0]["steps"] >= 500 and not sides[0]["success"] and sides[1]["success"]
              and sides[1]["steps"] <= args.max_right_steps)
        log.append({"scene": scene, "episode": str(episode),
                    "left": {k: sides[0][k] for k in ("success", "spl", "steps", "actions")},
                    "right": {k: sides[1][k] for k in ("success", "spl", "steps", "actions")},
                    "selected": ok})
        if ok:
            shown = max(sides[1]["steps"] + 1, min(60, sides[0]["steps"] + 1))
            write_video(sides, args.labels.split("|"), shown, args.out)
            break
    (args.out.with_suffix(".json")).write_text(json.dumps(log, indent=1))
    print(json.dumps([{k: v for k, v in r.items() if k != "left" and k != "right"} for r in log]))
    if not log or not log[-1]["selected"]:
        raise SystemExit("No candidate satisfied the requirement")


if __name__ == "__main__":
    main()
