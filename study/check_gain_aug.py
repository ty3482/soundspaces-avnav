"""Check the training-only source-gain augmentation on real Replica observations.

Builds one augmented and one plain StudyEnv on the same training scene and seed, resets
both through the same episodes, and checks that (1) the augmented spectrogram equals
log1p(g * expm1(plain)) for the episode gain g, (2) gains vary across episodes within
+-R dB, and (3) the plain env is untouched (gain 1).
"""

import argparse
from pathlib import Path

import numpy as np

from study.configuration import replica_config
from study.worker import StudyEnv
from ss_baselines.common.env_utils import make_env_fn


def build(cache, out, gain_db):
    config = replica_config(out, cache, seed=101, workers=1)
    config.defrost()
    if gain_db:
        config.STUDY_GAIN_AUG_DB = gain_db
    config.freeze()
    return make_env_fn(config, StudyEnv, 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=6)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plain, augmented = build(args.cache, args.out / "plain", 0.0), build(args.cache, args.out / "aug", 12.0)
    gains = []
    try:
        for _ in range(args.episodes):
            a, b = plain.reset(), augmented.reset()
            assert plain._gain == 1.0
            g = augmented._gain
            gains.append(20 * np.log10(g))
            expected = np.log1p(g * np.expm1(a["spectrogram"]))
            err = float(np.max(np.abs(expected - b["spectrogram"])))
            assert err < 1e-4, err
            for action in (1, 2, 1):  # forward, left, forward: gain persists within the episode
                a, *_ = plain.step(action=action)
                b, *_ = augmented.step(action=action)
                expected = np.log1p(g * np.expm1(a["spectrogram"]))
                assert float(np.max(np.abs(expected - b["spectrogram"]))) < 1e-4
    finally:
        plain.close()
        augmented.close()
    assert all(-12.0 <= x <= 12.0 for x in gains) and len(set(np.round(gains, 6))) == len(gains)
    print("gain augmentation OK; per-episode gains (dB):", np.round(gains, 2).tolist())


if __name__ == "__main__":
    main()
