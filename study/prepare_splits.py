"""Publish paired heard/unheard tests from the official Replica geometry."""

import argparse
import collections
import gzip
import hashlib
import json
import os
import random
import tempfile
from pathlib import Path


def read_episodes(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)["episodes"]


def write_episodes(path, episodes):
    payload = json.dumps({"episodes": episodes}, separators=(",", ":")).encode()
    path.write_bytes(gzip.compress(payload, compresslevel=6, mtime=0))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paired_episodes(geometry, sounds, seed):
    rng = random.Random(seed)
    shuffled_sounds = sorted(sounds)
    rng.shuffle(shuffled_sounds)
    return [
        {**episode, "info": {**episode["info"], "sound": shuffled_sounds[i % len(sounds)]}}
        for i, episode in enumerate(geometry)
    ]


def episode_key(episode):
    return episode["scene_id"], str(episode["episode_id"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    data = args.data
    output = args.output
    original = data / "datasets/audionav/replica/v1"
    train_files = sorted((original / "train_multiple").rglob("*.json.gz"))
    assert len(train_files) > 1, "Incomplete official Replica training split"
    validation_file = original / "val_multiple_unheard/val_multiple_unheard.json.gz"
    test_file = original / "test_telephone/test_telephone.json.gz"
    source_group = data / "sounds/1s_all_distractor"
    pools = {
        split: {sound.stem for sound in (source_group / split).glob("*.wav")}
        for split in ("train", "val", "test")
    }
    assert {name: len(pool) for name, pool in pools.items()} == {
        "train": 73,
        "val": 11,
        "test": 18,
    }
    assert len(set.union(*pools.values())) == sum(map(len, pools.values()))
    assert all((data / "sounds/1s_all" / (sound + ".wav")).is_file()
               for sound in set.union(*pools.values()))

    train_sounds = set()
    train_scenes = set()
    source_hashes = {}
    for path in train_files:
        for episode in read_episodes(path):
            train_sounds.add(episode["info"]["sound"])
            train_scenes.add(episode["scene_id"])
        source_hashes[str(path.relative_to(data))] = sha256(path)
    validation = read_episodes(validation_file)
    val_sounds = {episode["info"]["sound"] for episode in validation}
    val_scenes = {episode["scene_id"] for episode in validation}
    geometry = sorted(read_episodes(test_file), key=episode_key)
    test_scenes = {episode["scene_id"] for episode in geometry}
    assert train_sounds == pools["train"], sorted(train_sounds ^ pools["train"])
    assert val_sounds <= pools["val"], sorted(val_sounds - pools["val"])
    assert train_scenes.isdisjoint(test_scenes | val_scenes)
    assert test_scenes.isdisjoint(val_scenes)
    assert len(validation) == 500 and len(geometry) == 1000
    assert len({episode_key(episode) for episode in geometry}) == len(geometry)
    assert output.name not in {"LATEST", "INDEX.md"}
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".replica-", dir=output.parent))
    manifest = {
        "official_inputs": {
            **source_hashes,
            str(validation_file.relative_to(data)): sha256(validation_file),
            str(test_file.relative_to(data)): sha256(test_file),
        },
        "scenes": {"train": sorted(train_scenes), "val": sorted(val_scenes),
                   "test": sorted(test_scenes)},
        "sounds": {group: sorted(pool) for group, pool in pools.items()},
        "tests": {},
    }
    for label, pool, seed in (("heard", pools["train"], 414),
                              ("unheard", pools["test"], 415)):
        episodes = paired_episodes(geometry, pool, seed)
        path = staging / f"test_paired_{label}.json.gz"
        write_episodes(path, episodes)
        manifest["tests"][label] = {
            "file": path.name,
            "sha256": sha256(path),
            "episodes": len(episodes),
            "assignment_seed": seed,
            "sound_counts": dict(collections.Counter(e["info"]["sound"] for e in episodes)),
        }
    (staging / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    os.rename(staging, output)
    print(f"Published {len(geometry)} paired episodes in {output}")


if __name__ == "__main__":
    main()
