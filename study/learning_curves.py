"""Plot seed-matched SPL at scheduled checkpoints on the validation split."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from study.report import LABEL
from study.summarize import SEEDS, VARIANTS


COLORS = ("#162a3c", "#2876bd", "#db7723", "#168576", "#7954a1", "#ba3f56")


def load_curves(root, minimum_seeds):
    curves = {}
    for variant in VARIANTS:
        by_step = defaultdict(list)
        for seed in SEEDS:
            path = root / f"{variant}-{seed}"
            for checkpoint in path.glob("val-*.json"):
                steps = int(checkpoint.stem.split("-")[1])
                evaluation = json.loads(checkpoint.read_text())["summary"]
                assert evaluation["episodes"] == 500
                by_step[steps].append(evaluation["spl"])
        curve = []
        for steps, samples in sorted(by_step.items()):
            if len(samples) >= minimum_seeds:
                curve.append((steps, mean(samples), stdev(samples) if len(samples) > 1 else 0.0))
        if curve:
            curves[variant] = curve
    return curves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--minimum-seeds", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    curves = load_curves(args.runs, args.minimum_seeds)
    if not curves:
        raise ValueError("No completed validation checkpoints were found")
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(figsize=(10.4, 4.7), layout="constrained")
    for variant, color in zip(VARIANTS, COLORS):
        if variant not in curves:
            continue
        step, score, sd = zip(*curves[variant])
        x = [value / 1_000_000 for value in step]
        ax.plot(x, score, color=color, label=LABEL[variant], marker="o",
                linewidth=2.1, markersize=3.8)
        ax.fill_between(x, [max(0, m - s) for m, s in zip(score, sd)],
                        [min(1, m + s) for m, s in zip(score, sd)],
                        color=color, alpha=0.12, linewidth=0)
    ax.set_xlabel("Environment transitions (millions)")
    ax.set_ylabel("Validation SPL")
    ax.set_xlim(0.85, 5.15)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color="#dce5ef", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, 1.20), frameon=False)
    fig.savefig(args.output, dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
