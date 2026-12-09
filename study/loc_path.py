"""Offline gate (2026-12-09): is the sound PROPAGATION-PATH direction more predictable from binaural
cues in an unseen multi-room scene than the straight-line source bearing?

Same single-step MLP as study.loc_fit (native-rate cues, Replica training scenes), one model per
bearing target: 'euclid' (straight line to the source) and 'pathK' (node K graph steps along the
shortest receiver->source path, K in study.loc_data.PATH_STEPS = 2, 4, 8 nodes = 1, 2, 4 m on
Replica); each predicts (log1p Euclidean distance, cos, sin of its bearing). Reports Replica val
median absolute bearing error against the model's own target, per scene and distance band.
Decision rule (fixed before results, TASK_STATE 2026-12-09): a path target motivates retraining the
aux head only if on apartment_2 its error is <= 0.6 x the euclid model's error in both the d 3-6 and
d > 6 bands, while not worse than 1.5 x on frl_apartment_5.
Usage: python -m study.loc_path --data DIR
"""
import argparse
import json
from pathlib import Path

import numpy as np

from study.loc_fit import evaluate, fit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tr = np.load(args.data / "loc-replica-train_multiple.npz")
    va = np.load(args.data / "loc-replica-valH.npz")
    report = {}
    for name, col in (("euclid", None), ("path1m", 0), ("path2m", 1), ("path4m", 2)):
        def target(z):
            b = z["bearing"] if col is None else z["path_bearing"][:, col]
            return b.astype(np.float32)
        b = target(tr)
        y = np.stack([np.log1p(tr["dist"]), np.cos(b), np.sin(b)], 1).astype(np.float32)
        net, mean, std, loss = fit(tr["cues"].astype(np.float32), y, args.epochs, device)
        report[name] = evaluate(net, mean, std, va["cues"].astype(np.float32), va["dist"], target(va), va["scene"], device)
        print(name, "train mse", round(loss, 4))
        for s, bands in report[name].items():
            print("  ", f"{s:16s}", "  ".join(f"d{k} {v['bearing_med_deg']:5.1f}deg (n{v['n']})" for k, v in bands.items()))
    (args.data / "loc_path.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
