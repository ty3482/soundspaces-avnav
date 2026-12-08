"""Compose the talk's demo video from study/demo_cases.py rollouts (CPU only).

python -m study.demo_compose --rollouts DIR/rollouts --policy ours --hero apartment_1-22173 \
    --fonts FONT_DIR --out demo.mp4 --tally "92%" "65%"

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


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rollouts", type=Path, required=True)
    ap.add_argument("--policy", default="ours")
    ap.add_argument("--hero", required=True, help="<scene>-<episode> of the part-A episode")
    ap.add_argument("--fonts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tally", nargs=2, required=True, help="full-test success: ours avnav")
    a = ap.parse_args()
    font = fonts(a.fonts)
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
