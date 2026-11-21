"""Build the English report and matching editable PowerPoint and PDF deck."""

import argparse
import json
import shutil
from pathlib import Path
from statistics import mean, stdev

from study.summarize import METRICS, TESTS, VARIANTS


LABEL = {
    "baseline": "Baseline",
    "vision": "DINOv2 vision",
    "audio": "WavJEPA-Nat audio",
    "memory": "Transformer memory",
    "training": "BC + PPO",
    "combined": "Combined",
}
DARK = "122438"
COPY = "33485F"
TEAL = "087D71"
LIGHT = "E7F2F0"
MUTE = "677F92"


def fmt(stat, factor=100.0):
    if stat is None:
        return "—"
    value = f"{factor * stat['mean']:.2f}"
    return value if stat["sd"] is None else f"{value} ± {factor * stat['sd']:.2f}"


def metrics_table(summary, split):
    rows = [["Configuration", "Seeds", "Success", "SPL", "SNA", "Distance (m)"]]
    for row in summary["table"]:
        if row["split"] != split:
            continue
        rows.append([
            LABEL[row["variant"]], str(len(row["seeds"])),
            *[fmt(row["metrics"].get(metric), 1 if metric == "distance_to_goal" else 100)
              for metric in METRICS],
        ])
    return rows


def evidence(summary, split):
    rows = [r for r in summary["table"] if r["split"] == split]
    singles = [r for r in rows if r["variant"] in VARIANTS[1:-1] and r["spl_delta"]]
    if not singles:
        return ["Seed-matched comparisons are pending for this split."]
    best = max(singles, key=lambda r: r["spl_delta"]["mean"])
    delta = best["spl_delta"]
    strongest = f"{LABEL[best['variant']]} had the highest observed single-swap SPL change"
    findings = [f"{strongest} ({fmt(delta)} percentage points, {len(best['spl_delta_by_seed'])} paired seeds)."]
    if delta["mean"] <= 0:
        findings.append("All measured single swaps had mean SPL changes at or below zero.")
    elif delta["sd"] is not None:
        improved = sum(value > 0 for value in best["spl_delta_by_seed"].values())
        findings.append(f"That swap improved SPL in {improved} of {len(best['spl_delta_by_seed'])} seeds.")
    by_variant = {row["variant"]: row["spl_delta_by_seed"] for row in rows}
    audio, vision = by_variant.get("audio", {}), by_variant.get("vision", {})
    paired = [audio[seed] - vision[seed] for seed in sorted(audio.keys() & vision.keys())]
    if paired:
        difference = fmt({"mean": mean(paired), "sd": stdev(paired) if len(paired) > 1 else None})
        findings.append(f"Audio minus vision SPL was {difference} points across {len(paired)} matched seeds.")
    interaction = summary["combined_minus_sum_of_deltas"].get(split)
    if interaction:
        combined = next(row for row in rows if row["variant"] == "combined")
        findings.append(f"The combined policy changed SPL by {fmt(combined['spl_delta'])} points.")
        detail = interaction["mean_sd"]
        findings.append(
            f"The combined SPL change minus the sum of individual changes was {fmt(detail)} "
            f"points across {len(interaction['by_seed'])} matched seeds."
        )
    return findings


def report_text(summary, official, demo, curve=None):
    budget = summary["budget"]
    budget_line = (f"Each formal seed was trained for {budget:,} interactions."
                   if budget else "Comparable formal run results are pending.")
    result = [
        "# Audio-Visual Navigation in Replica",
        "",
        "## Research question",
        "",
        "We measure how changing RGB perception, binaural perception, memory, or learning from "
        "expert demonstrations affects Replica AudioGoal. The agent must navigate to a sound "
        "source using egocentric observations. We also measure the result of applying all four changes.",
        "",
        "## Experimental design",
        "",
        budget_line + " Seeds 101, 202, and 303 are matched across configurations. The reward, "
        "action set, scene inputs, and evaluation episodes are held fixed across configurations.",
        "",
        "- Baseline uses the SoundSpaces RGB-D CNN, binaural spectrogram CNN, GRU, and PPO.",
        "- Vision replaces the joint RGB-D CNN with frozen DINOv2 ViT-S/14 for RGB and a small "
        "depth CNN. Audio replaces the spectrogram CNN with frozen WavJEPA-Nat with two input channels.",
        "- Memory replaces the GRU with a causal Transformer over the last 32 observations. "
        "BC + PPO spends about 10% of its interaction budget on expert demonstrations.",
        "- The combined configuration applies the four fixed swaps and is trained independently.",
        "",
        "The original multi-sound training split has nine scenes. Checkpoints are selected by SPL on "
        "the official unheard-sound validation split (four scenes, 500 episodes). Our paired test "
        "uses the same 1,000 official telephone-test geometries on five held-out scenes for both "
        "heard and unheard conditions. Only the sound assignment changes. The audio pools contain "
        "73 training, 11 validation, and 18 held-out test clips.",
        "",
        "Success is the rate of a successful STOP. SPL weights success by path length. SNA weights "
        "success by action count. Distance is the final shortest-path distance to the goal.",
        "",
        "## Results",
    ]
    if official:
        result.extend([
            "",
            f"The released depth-and-audio policy scored {100 * official['spl']:.2f} SPL "
            f"on {official['episodes']} original telephone test episodes "
            f"(success {100 * official['success']:.2f}%). This checks the simulator and evaluator "
            "against an upstream policy.",
        ])
    for split in TESTS:
        result.extend(["", f"### {split.capitalize()} sounds", ""])
        table = metrics_table(summary, split)
        result.extend(["| " + " | ".join(table[0]) + " |",
                       "| " + " | ".join("---" for _ in table[0]) + " |"])
        result.extend("| " + " | ".join(row) + " |" for row in table[1:])
        result.extend(["", "Rates are percentages. Values show the mean and sample standard deviation "
                       "across the training seeds available for each row.", "", *evidence(summary, split)])
    paired_deltas = {(row["variant"], row["split"]): row["spl_delta"] for row in summary["table"]}
    result.extend(["", "### Paired SPL changes against the baseline", "",
                   "| Configuration | Heard (points) | Unheard (points) |",
                   "| --- | --- | --- |"])
    for variant in VARIANTS[1:]:
        cells = [fmt(paired_deltas.get((variant, split))) for split in TESTS]
        result.append(f"| {LABEL[variant]} | {' | '.join(cells)} |")
    result.extend(["", "Deltas pair each configuration with the baseline from the same seed. "
                   "The table gives mean and sample standard deviation of those differences."])
    if curve:
        result.extend(["", "### Learning curves", "",
                       f"![Validation SPL as a function of environment transitions]({curve.name})", "",
                       "Points show validation means. Shading shows one sample standard deviation "
                       "across the three training seeds. Each checkpoint evaluates the same 500 episodes."])
    result.extend(["", "## Compute and reproducibility", "",
                   f"Completed formal jobs account for {summary['allocated_gpu_hours']:.1f} allocated GPU-hours, "
                   "including their validation and final evaluation. Per-run costs and paired seed deltas "
                   "are in the accompanying results JSON.", "",
                   "| Configuration | GPU-hours per completed seed |",
                   "| --- | --- |"])
    for row in summary["table"]:
        if row["split"] == "heard":
            costs = list(row["allocated_gpu_hours_by_seed"].values())
            stats = {"mean": mean(costs), "sd": stdev(costs) if len(costs) > 1 else None} if costs else None
            result.append(f"| {LABEL[row['variant']]} | {fmt(stats, 1)} |")
    if summary["missing_runs"]:
        result.extend(["", "Incomplete comparison cells include " + ", ".join(summary["missing_runs"]) + "."])
    if demo:
        result.extend(["", "The paired navigation demo shows RGB and the traversed path at the same "
                       "episode geometry. The two selectable audio tracks preserve the binaural stream "
                       "for each policy. Seed 101 was fixed ahead of evaluation. The two displayed cases "
                       "illustrate opposing ends of the episode-level SPL difference, preferring episodes "
                       "that both policies finished within 100 actions. "
                       f"[Watch the demo]({demo.name})."])
    result.extend([
        "",
        "## Interpretation",
        "",
        "This study compares specific substitutions under a shared interaction budget. Sensor "
        "replacement changes architecture and representation together. Behavior cloning trades "
        "some on-policy PPO interactions for expert interactions within the same total budget. "
        "The combined comparison "
        "tests overall additivity. Pairwise effects would require additional configurations. "
        "Three training seeds limit the precision of close rankings.",
        "",
        "## References",
        "",
        "- Chen et al. *SoundSpaces: Audio-Visual Navigation in 3D Environments*. ECCV 2020. "
        "[Paper](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123510018.pdf)",
        "- Oquab et al. *DINOv2: Learning Robust Visual Features without Supervision*. "
        "[Code and weights](https://github.com/facebookresearch/dinov2)",
        "- HAMLET Lab. *WavJEPA-Nat Base*. "
        "[Model and weights](https://huggingface.co/labhamlet/wavjepa-nat-base)",
        "",
    ])
    return "\n".join(result)


def slide_spec(summary, official, demo, curve=None):
    budget = summary["budget"]
    baseline_note = (
        f"Released depth + audio policy: {100 * official['spl']:.1f} SPL on "
        f"{official['episodes']} official telephone episodes." if official else
        "The released depth + audio checkpoint provides the simulator sanity check."
    )
    slides = [
        ("What helps an agent follow sound?", "SoundSpaces AudioGoal on Replica",
         ["A controlled comparison of perception, memory, and training.", "December 2026"], None),
        ("One benchmark, four changes", "Research question",
         ["Navigate to a sound source using first-person RGB, depth, and binaural audio.",
          "Measure each change independently, then measure the same changes together.",
          "Prioritize unheard-sound SPL when interpreting gains."], None),
        ("Matched navigation episodes", "Replica test protocol",
         ["Nine train, four validation, and five test scenes.",
          "The heard and unheard tests share 1,000 layouts, starts, headings, and goals.",
          "Sound identities differ between the two tests. Checkpoint selection uses the held-out validation clips.",
          baseline_note], None),
        ("The six configurations", "Controlled intervention matrix",
         ["Baseline — RGB-D CNN + binaural spectrogram CNN + GRU + PPO.",
          "Vision / audio — replace only the corresponding encoder with frozen DINOv2 or WavJEPA-Nat.",
          "Memory — replace the GRU with a causal 32-step Transformer.",
          "Training — use expert demonstrations for about 10% of interactions, then use PPO.",
          "Combined — apply all four swaps."], None),
        ("Navigation on heard sounds", "Results · training sound identities", [],
         metrics_table(summary, "heard")),
        ("Navigation on unheard sounds", "Results · new sound identities", [],
         metrics_table(summary, "unheard")),
        ("What changed after the swaps?", "Paired seed comparisons",
         evidence(summary, "unheard") + [
             f"{budget:,} interactions per seed. {summary['allocated_gpu_hours']:.1f} GPU-hours "
             "in completed formal jobs." if budget else "Formal GPU cost is pending.",
          "Close rankings remain uncertain across three training seeds."
         ], None),
        ("Two policies, the same episode", "Trajectory demo",
         ["Baseline and combined first-person views with synchronized overhead paths.",
          "The goal marker is added for the audience. Each policy has its own stereo audio track.",
          f"Open {demo.name} for playback." if demo else "The demonstration clip is pending."], None),
        ("What these experiments support", "Takeaways and limitations",
         ["Report the observed benefit of each substitution at the tested interaction budget.",
          "Each encoder swap changes both architecture and representation.",
          "The combined experiment measures overall additivity. Pairwise effects require additional configurations.",
          "Code, split hashes, per-seed results, and GPU accounting accompany the report."], None),
    ]
    if curve:
        slides.insert(6, ("Learning curves on unheard sounds", "Validation across training budgets",
                          [], curve))
    return slides


def wrap(text, width, font, size):
    from reportlab.pdfbase.pdfmetrics import stringWidth

    lines = [""]
    for word in text.split():
        candidate = (lines[-1] + " " + word).lstrip()
        if lines[-1] and stringWidth(candidate, font, size) > width:
            lines.append(word)
        else:
            lines[-1] = candidate
    return lines


def render_deck(spec, pptx_path, pdf_path):
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.util import Inches, Pt
    from reportlab.lib.colors import HexColor
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen.canvas import Canvas

    deck = Presentation()
    deck.slide_width, deck.slide_height = Inches(13.333), Inches(7.5)
    pdf = Canvas(str(pdf_path), pagesize=(960, 540))

    def draw_text(slide, text, x, y, width, size, color=COPY, bold=False):
        font = "Helvetica-Bold" if bold else "Helvetica"
        lines = wrap(text, width, font, size)
        for i, line in enumerate(lines):
            top = y + i * 1.26 * size
            shape = slide.shapes.add_textbox(Pt(x), Pt(top), Pt(width + 4), Pt(size * 1.3))
            tf = shape.text_frame
            tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
            paragraph = tf.paragraphs[0]
            paragraph.text = line
            paragraph.font.name = "Arial"
            paragraph.font.bold = bold
            paragraph.font.size = Pt(size)
            paragraph.font.color.rgb = RGBColor.from_string(color)
            pdf.setFillColor(HexColor("#" + color))
            pdf.setFont(font, size)
            pdf.drawString(x, 540 - top - size, line)
        return 1.26 * size * len(lines)

    for title, subtitle, body, grid in spec:
        slide = deck.slides.add_slide(deck.slide_layouts[6])
        draw_text(slide, subtitle.upper(), 50, 42, 850, 14, TEAL, True)
        draw_text(slide, title, 50, 82, 850, 42, DARK, True)
        y = 165
        if isinstance(grid, Path):
            plot = ImageReader(str(grid))
            image_w, image_h = plot.getSize()
            height = min(326, (850 * image_h) / image_w)
            width = height * image_w / image_h
            x = (960 - width) / 2
            y = 151
            pdf.drawImage(plot, x, 540 - y - height, width, height, mask="auto")
            slide.shapes.add_picture(str(grid), Pt(x), Pt(y), Pt(width), Pt(height))
            draw_text(slide, "Mean SPL across three seeds. Shading shows ±1 sample standard deviation.",
                      56, 498, 850, 14, MUTE)
        elif grid is None:
            size, gap = (18, 10) if len(body) > 5 else (20, 12) if len(body) == 5 else (23, 17)
            for item in body:
                draw_text(slide, "•", 51, y, 22, size - 2, TEAL, True)
                y += draw_text(slide, item, 76, y, 805, size) + gap
            if y > 502:
                raise ValueError(f"Slide overflow: {title}")
        else:
            widths = (215, 62, 140, 140, 140, 152)
            for row_id, row in enumerate(grid):
                x = 50
                for column, (cell, width) in enumerate(zip(row, widths)):
                    if row_id == 0:
                        pdf.setFillColor(HexColor("#" + LIGHT))
                        pdf.rect(x, 540-y-36, width, 36, fill=1, stroke=0)
                        fill = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Pt(x), Pt(y), Pt(width), Pt(36))
                        fill.fill.solid()
                        fill.fill.fore_color.rgb = RGBColor.from_string(LIGHT)
                        fill.line.fill.background()
                    draw_text(slide, cell, x + 7, y + 8, width - 10, 16,
                              TEAL if row_id == 0 else DARK, row_id == 0 or column == 0)
                    x += width
                y += 38
            draw_text(slide, "Success, SPL and SNA are percentages. Values show mean ± seed SD.",
                      57, y + 15, 845, 15, MUTE)
        pdf.showPage()
    deck.save(str(pptx_path))
    pdf.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--official", type=Path)
    parser.add_argument("--demo", type=Path)
    parser.add_argument("--learning-curve", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    curve = None
    if args.learning_curve:
        curve = args.out / args.learning_curve.name
        shutil.copyfile(args.learning_curve, curve)
    if args.demo:
        (args.out / args.demo.name).symlink_to(args.demo.resolve(strict=True))
    summary = json.loads(args.summary.read_text())
    official = json.loads(args.official.read_text())["summary"] if args.official else None
    (args.out / "report.md").write_text(
        report_text(summary, official, args.demo, curve), encoding="utf-8"
    )
    (args.out / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    render_deck(slide_spec(summary, official, args.demo, curve), args.out / "presentation.pptx",
                args.out / "presentation.pdf")


if __name__ == "__main__":
    main()
