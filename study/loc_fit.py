"""Offline gate for a stand-alone sound-source localiser (data: study.loc_data).

Model: single-step MLP on binaural cues (120 -> 256 -> 256 -> 3) predicting
(log1p distance, cos bearing, sin bearing), the aux goal head's target, trained with MSE
(Adam 1e-3, 30 epochs, batch 512, inputs standardised on the training set, seed 0).
Training sets compared (each a list of loc-*.npz files with a cue key):
  R16   Replica training scenes, 16 kHz cues
  RM16  Replica + MP3D training scenes, 16 kHz cues
  R44   Replica training scenes, native 44.1 kHz cues
Evaluation: Replica val episodes, median absolute bearing error (deg) and mean |log1p d|
error per scene and distance band (d >= 0.75 m for bearing).
Usage: python -m study.loc_fit --data DIR [--epochs 30]
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn


def load(paths, key):
    parts = [np.load(p) for p in paths]
    x = np.concatenate([p[key] for p in parts]).astype(np.float32)
    d = np.concatenate([p["dist"] for p in parts]).astype(np.float32)
    b = np.concatenate([p["bearing"] for p in parts]).astype(np.float32)
    scene = np.concatenate([p["scene"] for p in parts])
    y = np.stack([np.log1p(d), np.cos(b), np.sin(b)], 1).astype(np.float32)
    return x, y, d, b, scene


def fit(x, y, epochs, device, seed=0):
    torch.manual_seed(seed)
    mean, std = x.mean(0), x.std(0) + 1e-6
    net = nn.Sequential(nn.Linear(x.shape[1], 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                        nn.Linear(256, 3)).to(device)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    X = torch.from_numpy((x - mean) / std).to(device)
    Y = torch.from_numpy(y).to(device)
    g = torch.Generator(device="cpu").manual_seed(seed)
    for epoch in range(epochs):
        order = torch.randperm(len(X), generator=g).to(device)
        total = 0.0
        for i in range(0, len(X), 512):
            idx = order[i:i + 512]
            loss = ((net(X[idx]) - Y[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss) * len(idx)
    return net, mean, std, total / len(X)


def evaluate(net, mean, std, x, d, b, scene, device):
    with torch.no_grad():
        p = net(torch.from_numpy((x - mean) / std).to(device)).cpu().numpy()
    err = np.degrees(np.abs((np.arctan2(p[:, 2], p[:, 1]) - b + np.pi) % (2 * np.pi) - np.pi))
    lerr = np.abs(p[:, 0] - np.log1p(d))
    out = defaultdict(dict)
    for s in sorted(set(scene.tolist())) + ["ALL"]:
        m = np.ones(len(d), bool) if s == "ALL" else scene == s
        for band, lo, hi in (("<3", 0.75, 3), ("3-6", 3, 6), (">6", 6, 1e9)):
            k = m & (d >= lo) & (d < hi)
            if k.sum():
                out[s][band] = {"n": int(k.sum()), "bearing_med_deg": round(float(np.median(err[k])), 1),
                                "logd_abs": round(float(lerr[k].mean()), 3)}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    R = [args.data / "loc-replica-train_multiple.npz"]
    M = [args.data / "loc-mp3d-train_multiple.npz"]
    V = args.data / "loc-replica-valH.npz"
    configs = {"R16": (R, "cues16"), "RM16": (R + M, "cues16"), "R44": (R, "cues")}
    report = {}
    for name, (paths, key) in configs.items():
        x, y, *_ = load(paths, key)
        net, mean, std, train_loss = fit(x, y, args.epochs, device)
        vx, _, vd, vb, vs = load([V], key)
        report[name] = {"train_n": len(x), "train_mse": round(train_loss, 4),
                        "val": evaluate(net, mean, std, vx, vd, vb, vs, device)}
        print(name, "train n", len(x), "mse", round(train_loss, 4))
        for s, bands in report[name]["val"].items():
            print("  ", f"{s:16s}", "  ".join(f"d{k} {v['bearing_med_deg']:5.1f}deg ld{v['logd_abs']:.2f} (n{v['n']})"
                                             for k, v in bands.items()))
    (args.data / "loc_fit.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
