"""Time the frozen encoders per rollout step and compare bfloat16 features with float32.

Uses real observations from the training split (5 environments, as in training) so the
audio and RGB inputs are realistic. Prints ms per call and feature agreement.
"""
import argparse
import json
import time

import torch

from study.configuration import replica_config
from study.evaluate import configure_runtime
from study.features import FrozenFeatures
from ss_baselines.common.env_utils import construct_envs
from study.worker import StudyEnv


def timeit(fn, n=30):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t) / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    configure_runtime(101)
    device = torch.device("cuda:0")
    config = replica_config(args.out, args.cache, seed=101, waveform=True)
    envs = construct_envs(config.clone(), StudyEnv)
    try:
        raw = envs.reset()
        for _ in range(3):
            raw = [o for o, *_ in envs.step([1] * envs.num_envs)]
    finally:
        envs.close()
    result = {}
    for prec in ("float32", "bfloat16"):
        f = FrozenFeatures(device, vision=True, audio=True, encoder_precision=prec)
        out = f(raw)
        result[prec] = {"ms_per_step_both": timeit(lambda: f(raw)),
                        "vision": out["vision_features"], "audio": out["audio_features"]}
        fa = FrozenFeatures(device, audio=True, encoder_precision=prec)
        result[prec]["ms_per_step_audio_only"] = timeit(lambda: fa(raw))
        fv = FrozenFeatures(device, vision=True, encoder_precision=prec)
        result[prec]["ms_per_step_vision_only"] = timeit(lambda: fv(raw))
        del f, fa, fv
        torch.cuda.empty_cache()
    report = {}
    for prec in result:
        report[prec] = {k: round(v, 2) for k, v in result[prec].items() if k.startswith("ms")}
    for key in ("vision", "audio"):
        a, b = result["float32"][key], result["bfloat16"][key]
        cos = torch.nn.functional.cosine_similarity(a, b, dim=1)
        report[f"{key}_bf16_vs_fp32"] = {"min_cosine": float(cos.min()),
                                         "max_rel_err": float(((a - b).norm(dim=1) / a.norm(dim=1)).max())}
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
