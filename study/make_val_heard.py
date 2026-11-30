"""Diagnostic split: the official validation geometry with heard (training) sounds.

The official validation (val_multiple_unheard) plays the 11 validation-pool sounds in the
validation scenes, while the paired tests play either the 73 training sounds (heard) or
the 18 test-pool sounds (unheard) on identical test geometry. This split keeps the 500
validation episodes (scenes, starts, goals) and only reassigns their sounds from the
training pool, exactly as study/prepare_splits.py does for the heard test, so a
validation-vs-test gap can be split into a sound effect and a scene effect.
"""

import argparse
import collections
import json
from pathlib import Path

from study.prepare_splits import paired_episodes, read_episodes, sha256, write_episodes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=416)
    args = parser.parse_args()
    original = args.data / "datasets/audionav/replica/v1"
    validation_file = original / "val_multiple_unheard/val_multiple_unheard.json.gz"
    train_pool = sorted(p.stem for p in (args.data / "sounds/1s_all_distractor/train").glob("*.wav"))
    assert len(train_pool) == 73
    geometry = read_episodes(validation_file)
    assert len(geometry) == 500
    episodes = paired_episodes(geometry, train_pool, args.seed)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    path = args.output / "val_paired_heard.json.gz"
    write_episodes(path, episodes)
    manifest = {
        "source": {str(validation_file.relative_to(args.data)): sha256(validation_file)},
        "file": path.name, "sha256": sha256(path), "episodes": len(episodes),
        "assignment_seed": args.seed,
        "sound_counts": dict(collections.Counter(e["info"]["sound"] for e in episodes)),
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {len(episodes)} episodes to {path}")


if __name__ == "__main__":
    main()
