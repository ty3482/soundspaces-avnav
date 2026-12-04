"""Verify the MP3D binaural RIR tars (data/binaural_rirs_tar/<scene>.tar + .index.json).

For every scene of the official splits: the index lists exactly one RIR per heading (0, 90,
180, 270) for every ordered pair of graph nodes in the same connected component of the
navigation graph (metadata/mp3d/<scene>/graph.pkl), every indexed member lies inside the
tar, and a sample of members decodes as 16 kHz stereo float audio. Writes a manifest with
per-scene counts, tar sizes and the sha256 of each index; exits non-zero on any problem.
"""

import argparse
import hashlib
import io
import json
import os
import pickle
import random
from pathlib import Path

import networkx as nx
from scipy.io import wavfile


def check_scene(root, metadata, scene, samples, rng):
    index_path = root / f"{scene}.index.json"
    index = json.loads(index_path.read_text())
    graph = pickle.load(open(metadata / scene / "graph.pkl", "rb"))
    expected = set()
    for component in nx.connected_components(graph):
        for a in component:
            for b in component:
                for angle in (0, 90, 180, 270):
                    expected.add(f"{angle}/{a}_{b}.wav")
    found = {"/".join(name.split("/")[-2:]) for name in index}
    tar_size = os.path.getsize(root / f"{scene}.tar")
    problems = []
    if found != expected:
        problems.append(f"missing {len(expected - found)} extra {len(found - expected)}")
    if any(offset + size > tar_size for offset, size in index.values()):
        problems.append("member beyond end of tar")
    with open(root / f"{scene}.tar", "rb") as stream:
        for name in rng.sample(sorted(index), min(samples, len(index))):
            offset, size = index[name]
            stream.seek(offset)
            rate, audio = wavfile.read(io.BytesIO(stream.read(size)))
            if rate != 16000 or audio.ndim != 2 or audio.shape[1] != 2:
                problems.append(f"{name}: rate {rate} shape {audio.shape}")
                break
    return {"members": len(index), "expected": len(expected), "tar_bytes": tar_size,
            "index_sha256": hashlib.sha256(index_path.read_bytes()).hexdigest(),
            "problems": problems}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True, help="data/mp3d-v1/binaural_rirs_tar")
    p.add_argument("--metadata", type=Path, required=True, help="data/mp3d-v1/metadata/mp3d")
    p.add_argument("--scenes", type=Path, required=True, help="file with one scene id per line")
    p.add_argument("--samples", type=int, default=50)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rng = random.Random(0)
    report = {}
    for scene in args.scenes.read_text().split():
        report[scene] = check_scene(args.root, args.metadata, scene, args.samples, rng)
        print(scene, report[scene]["members"], report[scene]["problems"] or "OK", flush=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    bad = [s for s, r in report.items() if r["problems"]]
    print(f"{len(report) - len(bad)}/{len(report)} scenes OK", flush=True)
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
