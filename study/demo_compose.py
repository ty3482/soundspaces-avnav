"""Compose the talk's demo video from study/demo_cases.py rollouts (CPU only).

python -m study.demo_compose --rollouts DIR/rollouts --policy ours --hero apartment_1-22173 \
    --fonts FONT_DIR --out demo.mp4 --tally "92%" "65%"
python -m study.demo_compose --rollouts DIR/rollouts --policy ours --baseline avnav --fonts FONT_DIR \
    --out demo.mp4 --contrast-card CARD.json      (comparison video, see frames_contrast_*)

Three parts, silent, about 25 s:
  A. one episode at 8 steps/s: the agent's camera, its two-ear loudness, and a top view;
  B. all sampled episodes side by side, fast-forwarded (24 steps/s), each ticked when reached;
  C. a closing card with the full-test-set success rates given by --tally.
The top view is drawn from the scene's navigation graph (0.5 m cells); it is for the audience
and is not an input of the agent.
"""

import argparse
import json
import pickle
import subprocess
from pathlib import Path

import imageio
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1664, 640, 30
PAGE, INK, SOFT = (252, 251, 249), (27, 27, 23), (85, 82, 74)
TILE, LINE = (233, 229, 221), (214, 209, 200)
AZ, AZT, OR = (0, 119, 208), (227, 240, 250), (223, 104, 21)
BASE = (118, 113, 104)  # baseline path / bar: warm grey


def fonts(directory):
    d = Path(directory)
    return {size_name: ImageFont.truetype(str(d / f"IBMPlexSans-{weight}.ttf"), size)
            for size_name, weight, size in (("lab", "Medium", 36), ("big", "SemiBold", 64),
                                            ("mid", "SemiBold", 44), ("tick", "SemiBold", 36))}


def check(d, x, y, size, color, width=6):
    """Hand-drawn tick (the slide font has no check-mark glyph); (x, y) is its left end."""
    d.line([(x, y), (x + size * 0.38, y + size * 0.36), (x + size, y - size * 0.5)], fill=color,
           width=width, joint="curve")


def forward(rotation):
    w, x, y, z = rotation
    return np.array([-2 * (x * z + w * y), -(1 - 2 * (x * x + y * y))])


class TopView:
    def __init__(self, data, box, margin=18):
        floor = data["graph"][np.abs(data["graph"][:, 1] - data["start"][1]) < 0.6]
        self.cells = floor[:, (0, 2)]
        lo, hi = self.cells.min(0) - 0.25, self.cells.max(0) + 0.25
        x0, y0, x1, y1 = box
        self.scale = min((x1 - x0 - 2 * margin) / (hi - lo)[0], (y1 - y0 - 2 * margin) / (hi - lo)[1])
        self.offset = np.array([(x0 + x1) / 2, (y0 + y1) / 2]) - (lo + hi) / 2 * self.scale
        self.data = data

    def pt(self, q):
        p = np.asarray(q, dtype=float) * self.scale + self.offset
        return float(p[0]), float(p[1])

    def draw(self, d, upto, width=5, tick=None, done=False):
        half = 0.25 * self.scale
        for c in self.cells:
            a, b = self.pt(c)
            d.rectangle((a - half, b - half, a + half, b + half), fill=TILE)
        steps = self.data["steps"]
        i = min(upto, len(steps) - 1)
        goal = self.pt(self.data["goal"][[0, 2]])
        r = max(7.0, 0.16 * self.scale)
        for k, ring in enumerate((2.2, 3.4)):
            d.ellipse((goal[0] - r * ring, goal[1] - r * ring, goal[0] + r * ring, goal[1] + r * ring),
                      outline=OR + (255,), width=max(2, int(r * 0.35)))
        d.ellipse((goal[0] - r, goal[1] - r, goal[0] + r, goal[1] + r), fill=OR)
        start = self.pt(self.data["start"][[0, 2]])
        d.ellipse((start[0] - r * 0.8, start[1] - r * 0.8, start[0] + r * 0.8, start[1] + r * 0.8),
                  outline=INK, width=3)
        line = [self.pt(s["position"][[0, 2]]) for s in steps[: i + 1]]
        if len(line) > 1:
            d.line(line, fill=AZ, width=width, joint="curve")
        a, b = line[-1]
        f = forward(steps[i]["rotation"])
        ra = r * 1.15
        d.ellipse((a - ra, b - ra, a + ra, b + ra), fill=AZ, outline=PAGE, width=3)
        d.line((a, b, a + f[0] * ra * 2.1, b + f[1] * ra * 2.1), fill=AZ, width=max(4, int(r * 0.5)))


def frames_hero(data, font, steps_per_second=8, hold=1.0):
    n = len(data["steps"])
    view = TopView(data, (820, 84, W - 24, H - 70))
    peak = max(max(s["loudness"]) for s in data["steps"] if s["loudness"]) or 1.0
    total = int(np.ceil((n - 1) / steps_per_second * FPS)) + int(hold * FPS)
    for f in range(total):
        i = min(n - 1, int(f * steps_per_second / FPS))
        done = i == n - 1
        img = Image.new("RGB", (W, H), PAGE)
        d = ImageDraw.Draw(img, "RGBA")
        d.text((40, 24), "What the agent sees", font=font["lab"], fill=SOFT)
        rgb = Image.fromarray(data["steps"][i]["rgb"]).resize((520, 520), Image.LANCZOS)
        img.paste(rgb, (40, 84))
        d.text((600, 24), "Hears", font=font["lab"], fill=SOFT)
        level = data["steps"][i]["loudness"] or [0, 0]
        for k, (name, v) in enumerate(zip(("L", "R"), level)):
            x = 608 + k * 92
            top, bottom = 84, 560
            d.rounded_rectangle((x, top, x + 56, bottom), radius=10, fill=TILE)
            hgt = (bottom - top) * min(1.0, float(v) / peak)
            if hgt > 4:
                d.rounded_rectangle((x, bottom - hgt, x + 56, bottom), radius=10, fill=AZ)
            d.text((x + 28, bottom + 36), name, font=font["lab"], fill=INK, anchor="mm")
        view.draw(d, i)
        d.text((W - 40, 24), "Top view (not given to the agent)", font=font["lab"], fill=SOFT, anchor="ra")
        ly = H - 40  # legend: sound source and agent path
        d.ellipse((832, ly - 13, 858, ly + 13), outline=OR, width=4)
        d.ellipse((840, ly - 5, 850, ly + 5), fill=OR)
        d.text((872, ly), "sound", font=font["lab"], fill=SOFT, anchor="lm")
        d.line((1000, ly, 1050, ly), fill=AZ, width=6)
        d.text((1064, ly), "agent", font=font["lab"], fill=SOFT, anchor="lm")
        if done and data["success"]:
            label = f"reached in {n - 1} steps"
            check(d, W - 40 - font["tick"].getlength(label) - 52, H - 44, 34, AZ)
            d.text((W - 40, H - 22), label, font=font["tick"], fill=AZ, anchor="rd")
        yield np.asarray(img)


def frames_grid(cases, font, steps_per_second=24, hold=1.5):
    cols, rows, gap, pad = 4, 2, 16, 24
    pw = (W - 2 * pad - (cols - 1) * gap) // cols
    ph = (H - 2 * pad - (rows - 1) * gap) // rows
    boxes, views = [], []
    for k, data in enumerate(cases):
        x0 = pad + (k % cols) * (pw + gap)
        y0 = pad + (k // cols) * (ph + gap)
        boxes.append((x0, y0, x0 + pw, y0 + ph))
        views.append(TopView(data, (x0, y0, x0 + pw, y0 + ph - 46), margin=12))
    longest = max(len(c["steps"]) for c in cases)
    total = int(np.ceil((longest - 1) / steps_per_second * FPS)) + int(hold * FPS)
    for f in range(total):
        t = int(f * steps_per_second / FPS)
        img = Image.new("RGB", (W, H), PAGE)
        d = ImageDraw.Draw(img, "RGBA")
        reached = 0
        for data, box, view in zip(cases, boxes, views):
            n = len(data["steps"])
            d.rounded_rectangle(box, radius=14, outline=LINE, width=2)
            view.draw(d, t, width=4)
            if t >= n - 1:
                ok = data["success"] > 0
                reached += ok
                if ok:
                    check(d, box[0] + 20, box[3] - 32, 30, AZ, width=5)
                d.text((box[0] + 64, box[3] - 12), f"{n - 1} steps" if ok else f"not reached · {n - 1} steps",
                       font=font["tick"], fill=AZ if ok else INK, anchor="ld")
        yield np.asarray(img), reached


def frames_card(font, count, tally, seconds=3.5):
    img = Image.new("RGB", (W, H), PAGE)
    d = ImageDraw.Draw(img)
    d.text((W / 2, 110), f"{count} / {count} random episodes reached", font=font["big"], fill=AZ, anchor="mm")
    d.text((W / 2, 250), "Success on all 1,000 test episodes with unheard sounds", font=font["lab"], fill=SOFT,
           anchor="mm")
    x0, x1 = 520, 1380
    for k, (name, value, color) in enumerate((("Ours", tally[0], AZ), ("AV-Nav", tally[1], (150, 145, 136)))):
        y = 340 + k * 120
        share = float(value.rstrip("%")) / 100
        d.text((x0 - 30, y + 30), name, font=font["mid"], fill=AZ if k == 0 else SOFT, anchor="rm")
        d.rounded_rectangle((x0, y, x1, y + 60), radius=12, fill=TILE)
        d.rounded_rectangle((x0, y, x0 + (x1 - x0) * share, y + 60), radius=12, fill=color)
        d.text((x0 + (x1 - x0) * share + 24, y + 30), value, font=font["mid"],
               fill=AZ if k == 0 else SOFT, anchor="lm")
    frame = np.asarray(img)
    for _ in range(int(seconds * FPS)):
        yield frame


def crossfade(a, b, n=9):
    for k in range(1, n + 1):
        w = k / (n + 1)
        yield (a * (1 - w) + b * w).astype(np.uint8)


# ---------------------------------------------------------------- comparison video
# Rollouts of two policies on the same episodes (study/demo_cases.py --contrast). Episodes are
# used in the order of episodes.json (a seeded random sample of the episodes the formal test
# scored as reached by the first policy and failed by the second). The re-run samples actions
# again, so an episode is shown only if the re-run repeats that outcome. Rule, fixed before
# looking at the video: the hero is the first such episode whose first-policy run takes at
# most 60 steps; the grid shows the next six.


def pick_contrast(rollouts, policy, baseline, hero_max=60, grid=6):
    keys = json.loads((rollouts / "episodes.json").read_text())
    pairs = []
    for s, e in keys:
        a, b = (rollouts / p / f"{s}-{e}.pkl" for p in (policy, baseline))
        if not (a.exists() and b.exists()):
            continue
        ours, base = pickle.load(open(a, "rb")), pickle.load(open(b, "rb"))
        if ours["success"] > 0 and base["success"] == 0:
            pairs.append((ours, base))
    hero = next(i for i, (o, _) in enumerate(pairs) if len(o["steps"]) - 1 <= hero_max)
    rest = [p for i, p in enumerate(pairs) if i != hero][:grid]
    return pairs[hero], rest, len(pairs), len(keys)


def outcome(data):
    n = len(data["steps"]) - 1
    if data["success"] > 0:
        return f"reached in {n} steps"
    if n >= 500:
        return "out of time (500 steps)"
    return f"stopped {data['distance_to_goal']:.1f} m away"


def cross(d, x, y, size, color, width=6):
    d.line([(x, y - size / 2), (x + size, y + size / 2)], fill=color, width=width)
    d.line([(x, y + size / 2), (x + size, y - size / 2)], fill=color, width=width)


def draw_paths(view, d, paths, width=5):
    """Floor, sound and start of view.data, then each (data, upto, color) path with its agent."""
    half = 0.25 * view.scale
    for c in view.cells:
        a, b = view.pt(c)
        d.rectangle((a - half, b - half, a + half, b + half), fill=TILE)
    goal = view.pt(view.data["goal"][[0, 2]])
    r = max(7.0, 0.16 * view.scale)
    for ring in (2.2, 3.4):
        d.ellipse((goal[0] - r * ring, goal[1] - r * ring, goal[0] + r * ring, goal[1] + r * ring),
                  outline=OR + (255,), width=max(2, int(r * 0.35)))
    d.ellipse((goal[0] - r, goal[1] - r, goal[0] + r, goal[1] + r), fill=OR)
    start = view.pt(view.data["start"][[0, 2]])
    d.ellipse((start[0] - r * 0.8, start[1] - r * 0.8, start[0] + r * 0.8, start[1] + r * 0.8),
              outline=INK, width=3)
    for data, upto, color in paths:
        steps = data["steps"]
        i = min(upto, len(steps) - 1)
        line = [view.pt(s["position"][[0, 2]]) for s in steps[: i + 1]]
        if len(line) > 1:
            d.line(line, fill=color, width=width, joint="curve")
        a, b = line[-1]
        f = forward(steps[i]["rotation"])
        ra = r * 1.15
        d.ellipse((a - ra, b - ra, a + ra, b + ra), fill=color, outline=PAGE, width=3)
        d.line((a, b, a + f[0] * ra * 2.1, b + f[1] * ra * 2.1), fill=color, width=max(4, int(r * 0.5)))


def verdict(d, font, x, y, data, color, anchor="l"):
    """Tick or cross plus outcome text; (x, y) = left (or right, anchor='r') middle."""
    text = outcome(data)
    ok = data["success"] > 0
    tw = font["tick"].getlength(text)
    x0 = x if anchor == "l" else x - tw - 48
    (check if ok else cross)(d, x0, y + (6 if ok else 0), 30, color, width=5)
    d.text((x0 + 48, y), text, font=font["tick"], fill=color, anchor="lm")


def frames_contrast_hero(ours, base, font, slow=10, fast=110, hold=1.6):
    """Same episode, baseline left and ours right, each with its camera; playback runs at
    `slow` steps/s until ours stops, then at `fast` steps/s until the baseline stops."""
    n_o, n_b = len(ours["steps"]) - 1, len(base["steps"]) - 1
    half = W // 2
    cam = 250
    panels = []
    for k, (data, name, color) in enumerate(((base, "AV-Nav", BASE), (ours, "Ours", AZ))):
        x0 = k * half
        panels.append((data, name, color, x0, TopView(data, (x0 + cam + 56, 70, x0 + half - 20, H - 66))))
    switch = n_o / slow
    end = switch + max(0, n_b - n_o) / fast
    total = int(np.ceil(end * FPS)) + int(hold * FPS)
    for f in range(total):
        t = f / FPS
        step = int(t * slow) if t < switch else int(n_o + (t - switch) * fast)
        img = Image.new("RGB", (W, H), PAGE)
        d = ImageDraw.Draw(img, "RGBA")
        d.line((half, 30, half, H - 30), fill=LINE, width=2)
        for data, name, color, x0, view in panels:
            n = len(data["steps"]) - 1
            i = min(step, n)
            d.text((x0 + 36, 24), name, font=font["mid"], fill=color)
            d.text((x0 + half - 24, 34), f"step {i}", font=font["lab"], fill=SOFT, anchor="ra")
            rgb = Image.fromarray(data["steps"][i]["rgb"]).resize((cam, cam), Image.LANCZOS)
            img.paste(rgb, (x0 + 36, 96))
            d.text((x0 + 36 + cam / 2, 96 + cam + 30), "camera", font=font["lab"], fill=SOFT, anchor="mm")
            ly = 96 + cam + 96  # legend of the top view
            d.ellipse((x0 + 40, ly - 15, x0 + 70, ly + 15), outline=OR, width=4)
            d.ellipse((x0 + 49, ly - 6, x0 + 61, ly + 6), fill=OR)
            d.text((x0 + 86, ly), "sound", font=font["lab"], fill=SOFT, anchor="lm")
            d.ellipse((x0 + 47, ly + 45, x0 + 63, ly + 61), outline=INK, width=3)
            d.text((x0 + 86, ly + 53), "start", font=font["lab"], fill=SOFT, anchor="lm")
            draw_paths(view, d, [(data, i, color)])
            if step >= n:
                verdict(d, font, x0 + 36, H - 40, data, color)
        yield np.asarray(img)


def frames_contrast_grid(pairs, font, header, hold=1.6):
    """Each cell overlays both paths on one top view; time runs at 30 steps/s for the first
    4 s, then at 110 steps/s, so 500-step timeouts finish in under 8 s."""
    cols, rows, gap, pad, top = 3, 2, 18, 24, 66
    pw = (W - 2 * pad - (cols - 1) * gap) // cols
    ph = (H - top - pad - (rows - 1) * gap) // rows
    cells = []
    for k, (ours, base) in enumerate(pairs):
        x0 = pad + (k % cols) * (pw + gap)
        y0 = top + (k // cols) * (ph + gap)
        cells.append(((x0, y0, x0 + pw, y0 + ph), TopView(ours, (x0, y0, x0 + pw, y0 + ph - 48), margin=10),
                      ours, base))
    longest = max(len(b["steps"]) for _, b in pairs)
    end = 4 + max(0, longest - 1 - 120) / 110
    total = int(np.ceil(end * FPS)) + int(hold * FPS)
    for f in range(total):
        t = f / FPS
        step = int(30 * t) if t < 4 else int(120 + 110 * (t - 4))
        img = Image.new("RGB", (W, H), PAGE)
        d = ImageDraw.Draw(img, "RGBA")
        d.text((pad, 14), header, font=font["lab"], fill=SOFT)
        lx = W - pad  # legend, right-aligned: grey = AV-Nav, blue = ours
        for name, color in (("Ours", AZ), ("AV-Nav", BASE)):
            tw = font["lab"].getlength(name)
            d.text((lx, 34), name, font=font["lab"], fill=color, anchor="rm")
            d.line((lx - tw - 66, 34, lx - tw - 16, 34), fill=color, width=6)
            lx -= tw + 100
        for box, view, ours, base in cells:
            d.rounded_rectangle(box, radius=14, outline=LINE, width=2)
            draw_paths(view, d, [(base, step, BASE), (ours, step, AZ)], width=4)
            y = box[3] - 26
            if step >= len(ours["steps"]) - 1:
                check(d, box[0] + 16, y + 6, 28, AZ, width=5)
                d.text((box[0] + 56, y), f"{len(ours['steps']) - 1} steps", font=font["tick"], fill=AZ,
                       anchor="lm")
            if step >= len(base["steps"]) - 1:
                cross(d, box[2] - 44, y, 26, BASE, width=5)
                d.text((box[2] - 58, y), "AV-Nav", font=font["tick"], fill=BASE, anchor="rm")
        yield np.asarray(img)


def frames_contrast_card(font, card, seconds=5.0):
    """card: {"only_ours": int, "only_base": int, "episodes": int,
              "bars": [[label, percent, "ours"|"other"|"base"], ...], "bars_title": str}"""
    img = Image.new("RGB", (W, H), PAGE)
    d = ImageDraw.Draw(img)
    d.text((W / 2, 70), f"AV-Nav fails, ours reaches: {card['only_ours']} of {card['episodes']:,} test episodes",
           font=font["mid"], fill=INK, anchor="mm")
    d.text((W / 2, 128), f"the other way round: {card['only_base']}", font=font["lab"], fill=SOFT, anchor="mm")
    d.text((W / 2, 222), card["bars_title"], font=font["lab"], fill=SOFT, anchor="mm")
    x0, x1 = 600, 1360
    colors = {"ours": AZ, "other": INK, "base": BASE}
    for k, (name, value, kind) in enumerate(card["bars"]):
        y = 280 + k * 112
        color = colors[kind]
        d.text((x0 - 30, y + 32), name, font=font["mid"], fill=color, anchor="rm")
        d.rounded_rectangle((x0, y, x1, y + 64), radius=12, fill=TILE)
        if kind == "other":  # reported by a paper, not re-run by us: outlined bar
            d.rounded_rectangle((x0, y, x0 + (x1 - x0) * value / 100, y + 64), radius=12, fill=PAGE,
                                outline=color, width=4)
        else:
            d.rounded_rectangle((x0, y, x0 + (x1 - x0) * value / 100, y + 64), radius=12, fill=color)
        d.text((x0 + (x1 - x0) * value / 100 + 24, y + 32), f"{value:.0f}%", font=font["mid"], fill=color,
               anchor="lm")
    frame = np.asarray(img)
    for _ in range(int(seconds * FPS)):
        yield frame


def write_contrast(a, font):
    (ours, base), grid, kept, sampled = pick_contrast(a.rollouts, a.policy, a.baseline)
    card = json.loads(a.contrast_card.read_text())
    header = f"{len(grid)} more random test episodes where AV-Nav fails"
    tmp = a.out.with_suffix(".part.mp4")
    last, still = None, None
    parts = [frames_contrast_hero(ours, base, font), frames_contrast_grid(grid, font, header),
             frames_contrast_card(font, card)]
    count = 0
    with imageio.get_writer(tmp, fps=FPS, codec="libx264", quality=9, macro_block_size=1,
                            pixelformat="yuv420p") as w:
        for k, part in enumerate(parts):
            first = True
            for frame in part:
                if first and last is not None:
                    for x in crossfade(last.astype(float), frame.astype(float)):
                        w.append_data(x)
                        count += 1
                first = False
                w.append_data(frame)
                count += 1
                last = frame
            if k == 0:
                still = last
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(tmp), "-c:v", "copy", "-movflags", "+faststart", str(a.out)], check=True)
    tmp.unlink()
    Image.fromarray(still).save(a.out.with_suffix(".still.png"))
    print(json.dumps({"out": str(a.out), "seconds": round(count / FPS, 1), "sampled": sampled,
                      "repeated_outcome": kept, "hero": list(ours["key"]),
                      "grid": [list(o["key"]) for o, _ in grid]}))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rollouts", type=Path, required=True)
    ap.add_argument("--policy", default="ours")
    ap.add_argument("--hero", help="<scene>-<episode> of the part-A episode")
    ap.add_argument("--baseline", help="second policy: write the comparison video instead")
    ap.add_argument("--contrast-card", type=Path, help="JSON for the closing card of the comparison video")
    ap.add_argument("--fonts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tally", nargs=2, help="full-test success: ours avnav")
    a = ap.parse_args()
    font = fonts(a.fonts)
    if a.baseline:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        return write_contrast(a, font)
    keys = json.loads((a.rollouts / "episodes.json").read_text())
    cases = [pickle.load(open(a.rollouts / a.policy / f"{s}-{e}.pkl", "rb")) for s, e in keys]
    hero = pickle.load(open(a.rollouts / a.policy / f"{a.hero}.pkl", "rb"))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(".part.mp4")
    last = None
    still = None
    with imageio.get_writer(tmp, fps=FPS, codec="libx264", quality=9, macro_block_size=1,
                            pixelformat="yuv420p") as w:
        for frame in frames_hero(hero, font):
            w.append_data(frame)
            last = frame
        first = True
        reached = 0
        for frame, reached in frames_grid(cases, font):
            if first:
                for x in crossfade(last.astype(float), frame.astype(float)):
                    w.append_data(x)
                first = False
            w.append_data(frame)
            last = frame
        still = last
        first = True
        for frame in frames_card(font, len(cases), a.tally):
            if first:
                for x in crossfade(last.astype(float), frame.astype(float)):
                    w.append_data(x)
                first = False
            w.append_data(frame)
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(tmp), "-c:v", "copy", "-movflags", "+faststart", str(a.out)], check=True)
    tmp.unlink()
    Image.fromarray(still).save(a.out.with_suffix(".still.png"))
    print(json.dumps({"out": str(a.out), "cases": len(cases), "reached": int(reached)}))


if __name__ == "__main__":
    main()
