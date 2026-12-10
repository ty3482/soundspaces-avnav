#!/usr/bin/env python3
"""Convert demo_cases.py rollout pickles (--internals) into compact JSON + JPEG sprite sheets
for the trace player (w-trace.js).

Usage: python3 -I convert_trace.py ROLLOUT_DIR OUT_TRACE_DIR

Per episode writes <scene>-<episode>.json, -rgb.jpg, -depth.jpg; plus index.json.
Coordinates: world x = position[0], z = position[2]. Belief cell (i, j) = origin + (i-120, j-120)*cell.
Cell sets (obstacle/free/visited/edges) are stored as per-step deltas (add/del) vs the previous step.
"""
import base64
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np
from PIL import Image

COLS = 10          # sprite sheet columns
GAMMA = 0.3        # belief display: 255 * exp(logp)**GAMMA
HALF = 120


def r(v, n=3):
    return round(float(v), n)


def flat(cells):
    return [int(c) for cell in cells for c in cell]


def flat_edges(edges):
    return [int(c) for e in edges for cell in e for c in cell]


def sprite(frames, path, quality=80):
    h, w = frames[0].shape[:2]
    rows = math.ceil(len(frames) / COLS)
    mode = "RGB" if frames[0].ndim == 3 else "L"
    sheet = Image.new(mode, (w * COLS, h * rows), 0)
    for k, f in enumerate(frames):
        sheet.paste(Image.fromarray(f, mode), ((k % COLS) * w, (k // COLS) * h))
    sheet.save(path, quality=quality, optimize=True)
    return {"cols": COLS, "w": w, "h": h, "n": len(frames)}


def delta(prev, cur):
    return sorted(cur - prev), sorted(prev - cur)


def convert(pkl, out):
    d = pickle.load(open(pkl, "rb"))
    scene, epi = d["key"]
    name = f"{scene}-{epi}"
    steps = d["steps"]
    inter = [s.get("internals") for s in steps]
    first = next(i for i in inter if i is not None)
    origin = [float(v) for v in first["pose"]["origin"]]
    cell = float(first["pose"]["cell"])
    graph = np.asarray(d["graph"], dtype=np.float64)
    gx, gz = graph[:, 0], graph[:, 2]
    tx = np.array([s["position"][0] for s in steps]); tz = np.array([s["position"][2] for s in steps])
    goal = np.asarray(d["goal"], dtype=np.float64)
    xs = np.concatenate([gx, tx, [goal[0]]]); zs = np.concatenate([gz, tz, [goal[2]]])
    x0, x1, z0, z1 = xs.min() - 2, xs.max() + 2, zs.min() - 2, zs.max() + 2
    i0 = max(0, int(math.floor((x0 - origin[0]) / cell)) + HALF)
    i1 = min(2 * HALF, int(math.ceil((x1 - origin[0]) / cell)) + HALF)
    j0 = max(0, int(math.floor((z0 - origin[1]) / cell)) + HALF)
    j1 = min(2 * HALF, int(math.ceil((z1 - origin[1]) / cell)) + HALF)

    depth_max = max(int(i["depth"].max()) for i in inter if i is not None) or 1
    rgb_frames, depth_frames = [], []
    prev = {k: set() for k in ("obstacle", "free", "visited", "bumps", "edges_seen")}
    out_steps = []
    for k, s in enumerate(steps):
        I = inter[k]
        rgb_frames.append(np.asarray(s["rgb"], dtype=np.uint8))
        st = {"pos": [r(s["position"][0]), r(s["position"][2])], "action": s.get("action")}
        if I is None:
            depth_frames.append(np.zeros((128, 128), np.uint8))
            out_steps.append(st)
            continue
        dep = I["depth"].astype(np.float32) * (255.0 / depth_max)
        depth_frames.append(np.clip(dep, 0, 255).astype(np.uint8))
        p = I["pose"]
        st["pose"] = [r(p["x"]), r(p["z"]), int(p["heading"])]
        st["level"] = r(p.get("level", 0.0), 2)
        st["aux"] = [[r(v, 4) for v in a] for a in I["aux"]]
        st["pg"] = [r(v, 4) for v in I["pointgoal_true"]]
        st["logits"] = [r(v, 3) for v in I["logits"]] if I.get("logits") is not None else None
        st["pick"] = int(I["policy_pick"]); st["planner"] = bool(I["by_planner"])
        st["cues"] = [r(v, 3) for v in np.asarray(I["cues"]).ravel()] if I.get("cues") is not None else None
        if I.get("wave") is not None:
            w = np.asarray(I["wave"], dtype=np.float32).reshape(2, 128, -1).max(-1)
            st["wave"] = [[r(v, 3) for v in ch] for ch in w]
            st["rms"] = [r(v, 4) for v in I["wave_rms"]]
        lp = np.asarray(I["belief"], dtype=np.float32)[i0:i1 + 1, j0:j1 + 1]
        b = np.clip(np.round(255 * np.exp(lp) ** GAMMA), 0, 255).astype(np.uint8)
        st["belief"] = base64.b64encode(b.tobytes()).decode()
        st["est"] = [r(v) for v in I["estimate"]]
        st["upd"] = int(I.get("belief_updates", 0))
        for key in prev:
            raw = I.get(key) or []
            cur = set(tuple(tuple(c) if isinstance(c, (tuple, list)) else c for c in e) if key in ("bumps", "edges_seen")
                      else tuple(e) for e in raw)
            add, rem = delta(prev[key], cur)
            fl = flat_edges if key in ("bumps", "edges_seen") else flat
            st["d_" + key] = [fl(add), fl(rem)]
            prev[key] = cur
        st["path"] = flat(I["path"]) if I.get("path") else None
        out_steps.append(st)

    rgb_meta = sprite(rgb_frames, out / f"{name}-rgb.jpg")
    depth_meta = sprite(depth_frames, out / f"{name}-depth.jpg")
    straight = float(np.hypot(goal[0] - d["start"][0], goal[2] - d["start"][2]))
    n_act = len(steps) - 1
    planner_steps = int(d.get("planner_steps", sum(1 for i in inter if i and i["by_planner"])))
    gate = (d.get("planner") or {}).get("stop_gate")
    meta = {"scene": scene, "episode": str(epi), "sound": d["sound"], "steps": n_act,
            "success": bool(d["success"] > 0.5), "spl": r(d["spl"]), "planner_steps": planner_steps,
            "straight": r(straight, 2), "final_dist": r(d["distance_to_goal"], 2)}
    data = {**meta, "goal": [r(goal[0]), r(goal[2])], "start": [r(d["start"][0]), r(d["start"][2])],
            "origin": [r(origin[0], 4), r(origin[1], 4)], "cell": cell,
            "graph": [v for x, z in zip(gx, gz) for v in (r(x, 2), r(z, 2))],
            "belief_box": {"i0": i0 - HALF, "j0": j0 - HALF, "ni": i1 - i0 + 1, "nj": j1 - j0 + 1, "gamma": GAMMA},
            "stop_gate": gate, "handover": (d.get("planner") or {}).get("handover"),
            "depth_max": depth_max, "rgb": rgb_meta, "depth": depth_meta, "steps": out_steps}
    (out / f"{name}.json").write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False))
    return name, meta


def label(m):
    s = "成功" if m["success"] else "失败"
    return f"{s} · {m['steps']} 步 · SPL {m['spl']:.2f} · {m['sound']}"


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    items = []
    for pkl in sorted(src.glob("*.pkl")):
        name, meta = convert(pkl, out)
        meta.update(file=f"{name}.json", label=label(meta))
        items.append(meta)
        print(name, meta["label"], flush=True)

    def order(m):
        if m["success"] and m["spl"] >= 0.8:
            return (0, -m["spl"])
        if m["success"]:
            return (1, m["spl"])
        return (2, 0)
    items.sort(key=order)
    for m in items:
        if m["success"] and m["spl"] < 0.8:
            m["label"] = "绕路 · " + m["label"]
    (out / "index.json").write_text(json.dumps({"episodes": items}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
