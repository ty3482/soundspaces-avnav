"""Seed ensemble vs its members on the same episodes (paired by episode).

Usage: python3 study/ensemble_compare.py <ensemble metrics.json> <member metrics.json>...

For every episode: d = ensemble SPL - mean over members of the member SPL (each member and the
ensemble sample actions at T=1, so d mixes the policy difference with sampling noise; pairing by
episode removes the episode-difficulty variance). Reports the means, d with a 95% bootstrap
interval over episodes (10,000 resamples, fixed seed), and the same against the best member.
Pre-registered rule (2026-12-09): the ensemble is adopted for a column only if, on VALIDATION,
the interval of d against the member mean lies above 0; the test split is then run once.
"""

import json
import random
import statistics as st
import sys


def load(path):
    data = json.load(open(path))
    return {(e["scene"], e["episode"]): e for e in data["episodes"]}, data


def interval(diffs, rounds=10000, seed=0):
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(rounds))
    return st.mean(diffs), means[int(0.025 * rounds)], means[int(0.975 * rounds) - 1]


def main(ensemble_path, member_paths):
    ens, meta = load(ensemble_path)
    members = [load(p)[0] for p in member_paths]
    keys = sorted(ens)
    for m, p in zip(members, member_paths):
        if sorted(m) != keys:
            raise SystemExit(f"episode sets differ: {p}")
    spl = lambda rows, k: 100 * rows[k]["spl"]
    member_means = [st.mean(spl(m, k) for k in keys) for m in members]
    best = max(range(len(members)), key=lambda i: member_means[i])
    d_mean = [spl(ens, k) - st.mean(spl(m, k) for m in members) for k in keys]
    d_best = [spl(ens, k) - spl(members[best], k) for k in keys]
    out = {
        "episodes": len(keys),
        "ensemble_spl": st.mean(spl(ens, k) for k in keys),
        "ensemble_success": 100 * st.mean(ens[k]["success"] for k in keys),
        "member_spl": member_means,
        "member_success": [100 * st.mean(m[k]["success"] for k in keys) for m in members],
        "vs_member_mean": interval(d_mean),
        "vs_best_member": interval(d_best),
        "members": meta.get("ensemble", {}).get("members"),
    }
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2:])
