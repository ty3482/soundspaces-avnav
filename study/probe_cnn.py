"""Learned (non-linear) probes on a generic binaural time-frequency input.

Does a plain CNN learn sound-independent direction/distance cues by itself once the
input keeps interaural phase? Same small CNN, three inputs from probe_audio.tf_features:
  mag    log power of each ear (what spectrogram CNNs and log-mel encoders see),
  phase  cos/sin of the per-band cross-spectrum phase only,
  both   all four channels.
Trained with three heads (goal bearing quadrant, within-one-node, log distance) on heard
sounds (70% of episodes), tested on the held-out episodes with heard and with unheard
sounds (identical trajectories). Several seeds per input.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

INPUTS = {"mag": [0, 1], "phase": [2, 3], "both": [0, 1, 2, 3]}


class Net(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.quadrant, self.near, self.dist = nn.Linear(64, 4), nn.Linear(64, 1), nn.Linear(64, 1)

    def forward(self, x):
        h = self.body(x)
        return self.quadrant(h), self.near(h).squeeze(1), self.dist(h).squeeze(1)


def metrics(model, x, d, device):
    from sklearn.metrics import balanced_accuracy_score, r2_score, roc_auc_score
    model.eval()
    with torch.no_grad():
        outs = [model(torch.from_numpy(x[i:i + 1024]).to(device)) for i in range(0, len(x), 1024)]
    q = torch.cat([o[0] for o in outs]).argmax(1).cpu().numpy()
    near = torch.cat([o[1] for o in outs]).sigmoid().cpu().numpy()
    dist = torch.cat([o[2] for o in outs]).cpu().numpy()
    m = d["quadrant"] >= 0
    y_near = (d["nodes"] <= 1).astype(int)
    return {"quadrant_bacc": balanced_accuracy_score(d["quadrant"][m], q[m]),
            "near_auc": roc_auc_score(y_near, near) if len(set(y_near)) > 1 else float("nan"),
            "logdist_r2": r2_score(np.log1p(d["nodes"]), dist)}


def run(heard, unheard, channels, seed, device, epochs=30):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n_eps = heard["episode"].max() + 1
    train = heard["episode"] < int(0.7 * n_eps)
    test = ~train
    x_h, x_u = heard["tf"][:, channels].astype(np.float32), unheard["tf"][:, channels].astype(np.float32)
    mean = x_h[train].mean(axis=(0, 2, 3), keepdims=True)
    std = x_h[train].std(axis=(0, 2, 3), keepdims=True) + 1e-6
    x_h, x_u = (x_h - mean) / std, (x_u - mean) / std
    xt = torch.from_numpy(x_h[train]).to(device)
    q = torch.from_numpy(heard["quadrant"][train]).long().to(device)
    near = torch.from_numpy((heard["nodes"][train] <= 1).astype(np.float32)).to(device)
    dist = torch.from_numpy(np.log1p(heard["nodes"][train]).astype(np.float32)).to(device)
    model = Net(len(channels)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    ce, bce, mse = nn.CrossEntropyLoss(ignore_index=-1), nn.BCEWithLogitsLoss(), nn.MSELoss()
    n = len(xt)
    for _ in range(epochs):
        model.train()
        for idx in np.array_split(rng.permutation(n), max(1, n // 256)):
            idx = torch.from_numpy(idx).to(device)
            oq, on, od = model(xt[idx])
            loss = ce(oq, q[idx]) + bce(on, near[idx]) + mse(od, dist[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    sub = lambda d: {k: d[k][test] for k in ("quadrant", "nodes")}
    return {"heard": metrics(model, x_h[test], sub(heard), device),
            "unheard": metrics(model, x_u[test], sub(unheard), device)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="directory with probe-{heard,unheard}.npz")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    heard = dict(np.load(args.data / "probe-heard.npz"))
    unheard = dict(np.load(args.data / "probe-unheard.npz"))
    assert (heard["nodes"] == unheard["nodes"]).all()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    results = {}
    for name, channels in INPUTS.items():
        runs = [run(heard, unheard, channels, s, device) for s in args.seeds]
        results[name] = {split: {k: [round(float(r[split][k]), 4) for r in runs] for k in runs[0][split]}
                         for split in ("heard", "unheard")}
        print(name, json.dumps(results[name]), flush=True)
    (args.data / "probe-cnn-results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
