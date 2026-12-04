"""How much sound identity is left in an audio representation?

Hypothesis being tested: the learned encoders stop badly near the goal for unheard sounds because
their embedding still encodes which sound is playing, so a policy trained on 73 sounds can key its
stop decision on sound identity. A source-invariant representation should carry little identity.

Data: runs/diag-repr-v1/data train-view0/1 (training scenes, 73 training sounds, two different
sounds at the same poses). A multinomial logistic regression predicts the sound from each
representation; train/test are split by episode (no shared trajectories). Also reported: the
same probe for quadrant (geometry) so identity can be compared with useful spatial content.
Second measure, at the representation's own scale (what a policy MLP sees, no
standardisation): pair_sensitivity = mean over held-out poses of ||z(sound a) - z(sound b)||^2
divided by 2 x the total variance of z; 0 = fully source-invariant, ~1 = varies with the sound
as much as across all samples. Uses the paired views (same pose, different sounds).
Representations:
  spectrum      per-ear log band power (2 x 64), time-averaged   -> carries the source spectrum
  ild_ipd       interaural log ratio + cos/sin IPD (3 x 64), time-averaged; proxy for the
                handcrafted binaural cues (source spectrum cancels by construction)
  <asset>       128-d embedding of a learned encoder from data/encoder_weights/<asset>
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def representations(x, assets, weights):
    from study.repr_train import TfCnn, tf_view
    x = x.astype(np.float32)
    out = {"spectrum": x[:, :2].mean(-1).reshape(len(x), -1),
           "ild_ipd": tf_view(x, "diff").mean(-1).reshape(len(x), -1)}
    for asset in assets:
        folder = Path(asset) if "/" in asset else weights / asset  # asset name or run directory
        payload = torch.load(folder / "encoder.pth", map_location="cpu")
        view = payload.get("input", "all")
        v = tf_view(x, view)
        net = TfCnn(in_channels=v.shape[1])
        missing, unexpected = net.load_state_dict(payload["encoder"], strict=True)
        assert not missing and not unexpected
        mean, std = (s.float() for s in payload["stats"])
        net.eval()
        z = []
        with torch.no_grad():
            for i in range(0, len(v), 1024):
                z.append(net((torch.from_numpy(v[i:i + 1024]) - mean) / std).numpy())
        out[asset if "/" not in asset else "/".join(Path(asset).parts[-2:])] = np.concatenate(z)
    return out


def probe(z, y, train, test):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import balanced_accuracy_score
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    clf.fit(z[train], y[train])
    return float(balanced_accuracy_score(y[test], clf.predict(z[test])))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--assets", nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-samples", type=int, default=12000)
    args = p.parse_args()
    rng = np.random.default_rng(0)
    d0, d1 = np.load(args.data / "train-view0.npz"), np.load(args.data / "train-view1.npz")
    poses = np.sort(rng.choice(len(d0["sound"]), min(args.max_samples // 2, len(d0["sound"])), replace=False))
    assert (d0["nodes"][poses] == d1["nodes"][poses]).all() and (d0["episode"][poses] == d1["episode"][poses]).all()
    x = np.concatenate([d0["tf"][poses], d1["tf"][poses]])
    sound = np.concatenate([d0["sound"][poses], d1["sound"][poses]])
    quad = np.concatenate([d0["quadrant"][poses], d1["quadrant"][poses]])
    ep = np.concatenate([d0["episode"][poses], d1["episode"][poses]])
    half = len(poses)
    episodes = np.unique(ep)
    test_eps = set(rng.choice(episodes, len(episodes) // 5, replace=False).tolist())
    test = np.array([e in test_eps for e in ep])
    train = ~test
    reps = representations(x, args.assets, args.weights)
    result = {"n_train": int(train.sum()), "n_test": int(test.sum()),
              "n_sounds": int(len(np.unique(sound))), "chance_sound": 1 / len(np.unique(sound)),
              "chance_quadrant": 0.25, "probes": {}}
    qmask_tr, qmask_te = train & (quad >= 0), test & (quad >= 0)
    for name, z in reps.items():
        za, zb = z[:half][test[:half]], z[half:][test[:half]]
        total = z[test].var(0).sum()
        result["probes"][name] = {"dim": int(z.shape[1]),
                                  "pair_sensitivity": float(((za - zb) ** 2).sum(1).mean() / (2 * total)),
                                  "sound_bacc": probe(z, sound, train, test),
                                  "quadrant_bacc": probe(z, quad, qmask_tr, qmask_te)}
        print(name, json.dumps(result["probes"][name]), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
