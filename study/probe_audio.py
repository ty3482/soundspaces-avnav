"""Linear probes: how much goal direction / distance / "at goal" information does an
audio representation carry, for heard versus unheard sounds?

Collection: on the paired test geometry (same episodes, heard or unheard sound), the agent
follows a fixed random walk (forward/left/right, seeded by the episode id, identical for
both sound pools) for --steps steps. Every step records the spectrogram-derived features
and the ground truth from the simulator graph:
  quadrant  goal bearing relative to the heading (0 front, 1 right, 2 back, 3 left),
            same convention as the closed-loop expert in study/worker.py;
  nodes     geodesic distance to the goal in grid nodes (0 = at the goal).
Features: the trained baseline audio CNN embedding (one checkpoint per seed) and two
hand-crafted ones (per-frequency interaural level difference; per-ear level spectrum).

Probes (sklearn, standardised linear models) are trained on heard-sound episodes and
tested on held-out episodes with heard and with unheard sounds (identical trajectories).
"""

import argparse
import json
import zlib
from pathlib import Path

import networkx as nx
import numpy as np
import torch

from study.configuration import replica_config
from study.evaluate import build_policy, load_policy
from study.features import features_for
from study.worker import episode_id, make_evaluation_worker


def ground_truth(sim):
    here, goal = sim._receiver_position_index, sim._source_position_index
    nodes = nx.shortest_path_length(sim.graph, here, goal)
    p1, p2 = sim.graph.nodes[here]["point"], sim.graph.nodes[goal]["point"]
    if here == goal:
        quadrant = -1
    else:
        bearing = np.rad2deg(np.arctan2(p2[2] - p1[2], p2[0] - p1[0]))
        quadrant = int(np.round(((bearing - sim.get_orientation()) % 360) / 90.0)) % 4
    return quadrant, nodes


BANDS = np.geomspace(100.0, 16000.0, 25)  # 24 log-spaced bands


def binaural_features(wave, rate=44100, n_fft=1024, hop=512):
    """Source-invariant interaural cues per band from the 2-channel waveform.

    For each band: ILD (dB), its std over frames, interaural coherence |E[L R*]| /
    sqrt(E|L|^2 E|R|^2) (lower with more reverberation, i.e. distance), and the
    interaural phase difference of the cross-spectrum as cos/sin. Ratios between the
    ears cancel the source spectrum and level for a single static source.
    """
    from scipy.signal import stft
    _, _, spec = stft(wave, fs=rate, nperseg=n_fft, noverlap=n_fft - hop, axis=-1)
    left, right = spec[0], spec[1]  # (freq, frames)
    freqs = np.linspace(0, rate / 2, left.shape[0])
    eps = 1e-12
    out = {"ild": [], "ild_std": [], "ic": [], "ipd_cos": [], "ipd_sin": []}
    for lo, hi in zip(BANDS[:-1], BANDS[1:]):
        band = (freqs >= lo) & (freqs < hi)
        if not band.any():  # narrow low bands can fall between FFT bins (43 Hz spacing)
            band = np.zeros_like(band)
            band[np.argmin(np.abs(freqs - np.sqrt(lo * hi)))] = True
        l, r = left[band], right[band]
        pl, pr = (np.abs(l) ** 2).mean(), (np.abs(r) ** 2).mean()
        cross = (l * np.conj(r)).mean()
        frame_ild = 10 * np.log10(((np.abs(l) ** 2).mean(0) + eps) / ((np.abs(r) ** 2).mean(0) + eps))
        out["ild"].append(10 * np.log10((pl + eps) / (pr + eps)))
        out["ild_std"].append(frame_ild.std())
        out["ic"].append(np.abs(cross) / np.sqrt(pl * pr + eps))
        phase = np.angle(cross)
        out["ipd_cos"].append(np.cos(phase))
        out["ipd_sin"].append(np.sin(phase))
    out = {k: np.asarray(v, dtype=np.float32) for k, v in out.items()}
    for k, v in out.items():
        if not np.isfinite(v).all():
            raise ValueError(f"non-finite binaural feature {k}")
    return out


TF_BANDS = np.geomspace(100.0, 16000.0, 65)  # 64 log-spaced bands
TF_POOL = 4  # frames averaged together


def tf_features(wave, rate=44100, n_fft=1024, hop=512):
    """Generic time-frequency binaural input, no hand-made cue formulas: per (band, frame)
    the log power of each ear and the phase of the band-averaged cross-spectrum (cos, sin).
    Channels: [log|L|^2, log|R|^2, cos IPD, sin IPD]; float16, shape (4, 64, frames/4)."""
    from scipy.signal import stft
    _, _, spec = stft(wave, fs=rate, nperseg=n_fft, noverlap=n_fft - hop, axis=-1)
    freqs = np.linspace(0, rate / 2, spec.shape[1])
    frames = spec.shape[-1] // TF_POOL * TF_POOL
    spec = spec[..., :frames]
    out = np.zeros((4, len(TF_BANDS) - 1, frames // TF_POOL), dtype=np.float32)
    for k, (lo, hi) in enumerate(zip(TF_BANDS[:-1], TF_BANDS[1:])):
        band = (freqs >= lo) & (freqs < hi)
        if not band.any():
            band = np.zeros_like(band)
            band[np.argmin(np.abs(freqs - np.sqrt(lo * hi)))] = True
        l, r = spec[0, band], spec[1, band]  # (bins, frames)
        pool = lambda x: x.reshape(x.shape[0], -1, TF_POOL).mean(axis=(0, 2))
        out[0, k] = np.log10(pool(np.abs(l) ** 2) + 1e-12)
        out[1, k] = np.log10(pool(np.abs(r) ** 2) + 1e-12)
        cross = pool(l * np.conj(r))
        out[2, k], out[3, k] = np.cos(np.angle(cross)), np.sin(np.angle(cross))
    if not np.isfinite(out).all():
        raise ValueError("non-finite tf features")
    return out.astype(np.float16)


def expert_step(sim):
    """Closed-loop shortest-path action (as StudyEnv.expert_action_closed_loop); None at goal."""
    here, goal = sim._receiver_position_index, sim._source_position_index
    if here == goal:
        return None
    nxt = nx.shortest_path(sim.graph, source=here, target=goal)[1]
    p1, p2 = sim.graph.nodes[here]["point"], sim.graph.nodes[nxt]["point"]
    direction = int(np.around(np.rad2deg(np.arctan2(p2[2] - p1[2], p2[0] - p1[0])))) % 360
    turn = (direction - sim.get_orientation()) % 360
    return 1 if turn == 0 else (2 if turn == 270 else 3)


def collect(args, label, split_file, checkpoints, device):
    config = replica_config(args.out / f"env-{label}", args.cache, label, split_path=split_file,
                            seed=2027, workers=1, waveform="both")
    from habitat.datasets import make_dataset
    dataset = make_dataset(config.TASK_CONFIG.DATASET.TYPE, config=config.TASK_CONFIG.DATASET)
    every = sorted(episode_id(e) for e in dataset.episodes)
    keys = every[:: max(1, len(every) // args.episodes)][: args.episodes]  # spread over scenes
    env = make_evaluation_worker(config, ("episode", keys), 0)
    features = features_for("baseline", device, "float32")

    class Shim:  # build_policy expects vector-env style spaces
        observation_spaces = [env.observation_space]
        action_spaces = [env.action_space]

    encoders = []
    for path in checkpoints:
        policy = build_policy(Shim, config, features, "baseline", device).eval()
        load_policy(policy, path)
        encoders.append(policy.net.audio_encoder)
    rows = {"cnn": [[] for _ in encoders], "ild": [], "level": [], "quadrant": [], "nodes": [],
            "episode": [], "bin_ild": [], "bin_ild_std": [], "bin_ic": [], "bin_ipd": [], "tf": []}
    seen = {}
    with torch.no_grad():
        for _ in range(len(keys)):
            obs = env.reset()
            key = episode_id(env.habitat_env.current_episode)
            seen[key] = len(seen)
            rng = np.random.default_rng(zlib.crc32(repr(key).encode()))
            sim = env.habitat_env.sim
            for step in range(args.steps):
                spec = obs["spectrogram"]  # (freq, time, 2) log1p magnitudes
                batch = features([obs])
                for i, encoder in enumerate(encoders):
                    rows["cnn"][i].append(encoder(batch)[0].float().cpu().numpy())
                rows["ild"].append((spec[:, :, 0] - spec[:, :, 1]).mean(axis=1))
                rows["level"].append(spec.mean(axis=1).reshape(-1))
                cues = binaural_features(np.asarray(obs["audiogoal"], dtype=np.float64))
                rows["bin_ild"].append(cues["ild"])
                rows["bin_ild_std"].append(cues["ild_std"])
                rows["bin_ic"].append(cues["ic"])
                rows["bin_ipd"].append(np.concatenate([cues["ipd_cos"], cues["ipd_sin"]]))
                rows["tf"].append(tf_features(np.asarray(obs["audiogoal"], dtype=np.float64)))
                quadrant, nodes = ground_truth(sim)
                rows["quadrant"].append(quadrant)
                rows["nodes"].append(nodes)
                rows["episode"].append(seen[key])
                # 70% shortest-path step toward the goal, 30% random; random once at the
                # goal, so samples cover every distance including 0 and 1 node. Decisions
                # depend only on the episode-seeded rng and geometry, never on the audio.
                expert = expert_step(sim)
                if expert is None or rng.random() < 0.3:
                    action = int(rng.choice([1, 2, 3], p=[0.6, 0.2, 0.2]))
                else:
                    action = expert
                obs, _, done, _ = env.step(action=action)
                if done:
                    break
    env.close()
    out = {k: np.asarray(v) for k, v in rows.items() if k != "cnn"}
    for i, emb in enumerate(rows["cnn"]):
        out[f"cnn{i}"] = np.asarray(emb)
    out["keys"] = np.asarray([f"{a}|{b}" for a, b in sorted(seen, key=seen.get)])
    np.savez_compressed(args.out / f"probe-{label}.npz", **out)
    return out


def probes(heard, unheard, n_models, train_fraction=0.7):
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import balanced_accuracy_score, r2_score, roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    assert (heard["keys"] == unheard["keys"]).all() and (heard["nodes"] == unheard["nodes"]).all()
    n_eps = heard["episode"].max() + 1
    train = heard["episode"] < int(train_fraction * n_eps)
    test = ~train
    feats = {f"cnn{i}": f"cnn{i}" for i in range(n_models)}
    feats.update({"ild": "ild", "level": "level", "ild+level": ("ild", "level"),
                  "bin_ic": "bin_ic", "bin_ipd": "bin_ipd",
                  "binaural": ("bin_ild", "bin_ild_std", "bin_ic", "bin_ipd"),
                  "cnn0+binaural": ("cnn0", "bin_ild", "bin_ild_std", "bin_ic", "bin_ipd")})
    results = {}

    def safe(metric, y, *rest):
        return metric(y, *rest) if len(np.unique(y)) > 1 else float("nan")

    for name, cols in feats.items():
        def x(d):
            return np.hstack([d[c] for c in cols]) if isinstance(cols, tuple) else d[cols]
        res = {}
        # bearing quadrant (excluding at-goal samples)
        mask_tr = train & (heard["quadrant"] >= 0)
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
        clf.fit(x(heard)[mask_tr], heard["quadrant"][mask_tr])
        for tag, d in (("heard", heard), ("unheard", unheard)):
            m = test & (d["quadrant"] >= 0)
            res[f"quadrant_bacc_{tag}"] = balanced_accuracy_score(d["quadrant"][m], clf.predict(x(d)[m]))
        # within one node of the goal (the stop decision)
        near = lambda d: (d["nodes"] <= 1).astype(int)
        if len(np.unique(near(heard)[train])) > 1:
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
            clf.fit(x(heard)[train], near(heard)[train])
            for tag, d in (("heard", heard), ("unheard", unheard)):
                res[f"near_auc_{tag}"] = safe(roc_auc_score, near(d)[test],
                                              clf.predict_proba(x(d)[test])[:, 1])
        # log geodesic distance
        reg = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        reg.fit(x(heard)[train], np.log1p(heard["nodes"][train]))
        for tag, d in (("heard", heard), ("unheard", unheard)):
            res[f"logdist_r2_{tag}"] = r2_score(np.log1p(d["nodes"][test]), reg.predict(x(d)[test]))
        # in-distribution reference for unheard: train and test on unheard episodes
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
        mtr, mte = train & (unheard["quadrant"] >= 0), test & (unheard["quadrant"] >= 0)
        clf.fit(x(unheard)[mtr], unheard["quadrant"][mtr])
        res["quadrant_bacc_unheard_trained_on_unheard"] = balanced_accuracy_score(
            unheard["quadrant"][mte], clf.predict(x(unheard)[mte]))
        results[name] = {k: round(float(v), 4) for k, v in res.items()}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True, help="directory with test_paired_*.json.gz")
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--steps", type=int, default=30)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    data = {label: collect(args, label, args.splits / f"test_paired_{label}.json.gz",
                           args.checkpoints, device)
            for label in ("heard", "unheard")}
    results = probes(data["heard"], data["unheard"], len(args.checkpoints))
    results["_meta"] = {"samples": int(len(data["heard"]["nodes"])), "episodes": args.episodes,
                        "steps": args.steps, "checkpoints": [str(p) for p in args.checkpoints],
                        "quadrant_counts": np.bincount(data["heard"]["quadrant"] + 1).tolist(),
                        "near_goal_fraction": float((data["heard"]["nodes"] <= 1).mean()),
                        "walk": "70% closed-loop expert, 30% random (fwd .6/left .2/right .2)"}
    (args.out / "probe-results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
