"""Build the presentation mockup deck.

Run from the repo root:

    .venv/bin/python notes/presentation/make_slides.py

Writes notes/presentation/slides.pptx: a 16:9 planning mockup of the
middle segment of the honors talk (~4 minutes, 5 slides). Speaker notes
carry the talking points. Import into Google Slides via File > Import
slides.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib as mpl


mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
from PIL import Image as PILImage
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt


if TYPE_CHECKING:
    from pptx.slide import Slide


HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
SHEETS = HERE / "media" / "sheets"
VERDICTS = HERE / "media" / "verdicts"
LOGOS = HERE / "media" / "logos"
LOGO_CACHE = FIG / "logos"
LOGO_AREA = 0.20  # square inches of visible logo, equalized across cards

DARK = RGBColor(0x1F, 0x38, 0x64)
BLUE = RGBColor(0x48, 0x78, 0xA8)
GRAY = RGBColor(0x44, 0x44, 0x44)
LIGHT = RGBColor(0xDC, 0xE6, 0xF1)
PALE = RGBColor(0xF2, 0xF2, 0xF2)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]


def new_slide() -> Slide:
    """Add a blank slide."""
    return prs.slides.add_slide(BLANK)


def add_title(slide: Slide, text: str, top: float = 0.32) -> None:
    """Big slide title with the blue underline bar."""
    box = slide.shapes.add_textbox(
        Inches(0.55), Inches(top), Inches(12.2), Inches(0.85)
    )
    tf = box.text_frame
    tf.word_wrap = True
    run = tf.paragraphs[0].add_run()
    run.text = text
    run.font.size = Pt(30)
    run.font.bold = True
    run.font.color.rgb = DARK
    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        Inches(0.58),
        Inches(top + 0.78),
        Inches(2.2),
        Inches(0.045),
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = BLUE
    bar.line.fill.background()


def add_bullets(
    slide: Slide,
    items: list[str],
    left: float,
    top: float,
    width: float,
    height: float,
    size: int = 15,
    color: RGBColor = GRAY,
) -> None:
    """Bulleted text box."""
    box = slide.shapes.add_textbox(
        Inches(left), Inches(top), Inches(width), Inches(height)
    )
    tf = box.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        run = p.add_run()
        run.text = "•  " + item
        run.font.size = Pt(size)
        run.font.color.rgb = color
        p.space_after = Pt(7)


def add_heading(
    slide: Slide,
    text: str,
    left: float,
    top: float,
    width: float,
    size: int = 16,
) -> None:
    """Small blue section heading."""
    box = slide.shapes.add_textbox(
        Inches(left), Inches(top), Inches(width), Inches(0.4)
    )
    run = box.text_frame.paragraphs[0].add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.bold = True
    run.font.color.rgb = BLUE


def set_notes(slide: Slide, text: str) -> None:
    """Speaker notes for the slide."""
    frame = slide.notes_slide.notes_text_frame
    if frame is not None:
        frame.text = text


def normalized_logo(name: str) -> tuple[Path, float]:
    """Trim a logo to its visible content; return (path, aspect ratio).

    The sources are mislabeled (qwen.png is AVIF, nvidia.png is a
    palette PNG) and python-pptx only accepts a fixed set of image
    formats.
    """
    LOGO_CACHE.mkdir(parents=True, exist_ok=True)
    out = LOGO_CACHE / f"{name}.png"
    with PILImage.open(LOGOS / f"{name}.png") as im:
        rgba = im.convert("RGBA")
    bbox = rgba.getbbox()
    if bbox:
        rgba = rgba.crop(bbox)
    rgba.save(out, "PNG")
    w, h = rgba.size
    return out, w / h


def logo_size(aspect: float) -> tuple[float, float]:
    """Equalize perceived size: same visible area for every logo."""
    h = (LOGO_AREA / aspect) ** 0.5
    w = aspect * h
    if w > 0.95:
        w, h = 0.95, 0.95 / aspect
    if h > 0.5:
        w, h = aspect * 0.5, 0.5
    return w, h


def json_panel_png(name: str) -> Path:
    """Render a clip's model verdict as a dark code-window image.

    PPTX text boxes mis-render the closing brace in some viewers, so
    the JSON is drawn as an image for guaranteed brace alignment.
    """
    with (VERDICTS / f"{name}.json").open() as f:
        v = json.load(f)
    raw = json.dumps(
        {
            "is_curling_throw": v["is_curling_throw"],
            "confidence": v["confidence"],
            "reason": v["reason"],
            "description": v["description"],
        },
        indent=2,
    )
    lines = []
    for first in raw.split("\n"):
        line = first
        while len(line) > 70:
            cut = line.rfind(" ", 0, 70)
            if cut <= 2:
                cut = 70
            lines.append(line[:cut])
            line = "    " + line[cut:].lstrip()
        lines.append(line)

    fs = 9.5
    lh = fs * 1.4 / 72
    fig_w = 5.85
    header_h, pad_x, top_pad = 0.34, 0.24, 0.18
    fig_h = header_h + top_pad + len(lines) * lh + 0.18
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=200)
    fig.patch.set_alpha(0)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, fig_w)
    ax.set_ylim(0, fig_h)
    ax.axis("off")

    card = FancyBboxPatch(
        (0.02, 0.06),
        fig_w - 0.07,
        fig_h - 0.10,
        boxstyle="round,pad=0,rounding_size=0.10",
        facecolor="#20262F",
        edgecolor="#3A4350",
        linewidth=1.2,
        zorder=2,
    )
    ax.add_patch(
        FancyBboxPatch(
            (0.06, 0.02),
            fig_w - 0.07,
            fig_h - 0.10,
            boxstyle="round,pad=0,rounding_size=0.10",
            facecolor=(0, 0, 0, 0.16),
            edgecolor="none",
            zorder=1,
        )
    )
    ax.add_patch(card)
    header = Rectangle(
        (0.02, fig_h - 0.04 - header_h),
        fig_w - 0.07,
        header_h,
        facecolor="#2A313C",
        edgecolor="none",
        zorder=3,
    )
    header.set_clip_path(card)
    ax.add_patch(header)
    for i, c in enumerate(["#FF5F57", "#FEBC2E", "#28C840"]):
        ax.add_patch(
            Circle(
                (0.26 + i * 0.18, fig_h - 0.04 - header_h / 2),
                0.055,
                facecolor=c,
                edgecolor="none",
                zorder=4,
            )
        )
    ax.text(
        0.88,
        fig_h - 0.04 - header_h / 2,
        f"{name.split('_', maxsplit=1)[0]}.json",
        va="center",
        ha="left",
        fontsize=8.5,
        family="monospace",
        color="#8B93A5",
        zorder=4,
    )
    y = fig_h - 0.04 - header_h - top_pad
    for line in lines:
        ax.text(
            pad_x,
            y,
            line,
            va="top",
            ha="left",
            fontsize=fs,
            family="monospace",
            color="#D5DCE6",
            zorder=4,
        )
        y -= lh
    out = FIG / f"json_{name}.png"
    fig.savefig(out, transparent=True)
    plt.close(fig)
    return out


# --- Slide 1: context, naive pass, model selection ------------------------
s = new_slide()
add_title(s, "From fixed cameras to live broadcasts")
box = s.shapes.add_textbox(
    Inches(0.6), Inches(1.2), Inches(12.1), Inches(0.65)
)
tf = box.text_frame
tf.word_wrap = True
run = tf.paragraphs[0].add_run()
run.text = (
    "Now: professional broadcasts, where cameras switch, zoom, "
    "and overlay graphics."
)
run.font.size = Pt(15)
run.font.italic = True
run.font.color.rgb = GRAY
add_bullets(
    s,
    [
        (
            "Scope: three pro wheelchair curling matches, two Paralympics, "
            "~2.5 h each"
        ),
        "Ground truth: 377 throws from a manual full-match review",
        (
            "Naive pass: consecutive 10 s clips, LLM on everything: F1 87.3% "
            "on one match (836 clips)"
        ),
        "Works, but slow, wasteful, and noisy at scale",
    ],
    0.6,
    1.95,
    12.1,
    2.3,
    size=15,
)
add_heading(s, "Local vision models tested:", 0.6, 4.35, 8.0, size=14)
cards = [
    ("Qwen3-VL-8B-Instruct", "F16", "qwen", False),
    ("Cosmos3-Nano", "BF16", "nvidia", False),
    ("Qwen3.8-27B", "UD-Q5_K_XL", "qwen", False),
    ("Qwen4-35B-A3B", "UD-Q6_K_XL", "qwen", False),
    ("Muse-Glimmer-1.5-30B", "UD-Q4_K_XL", "meta", True),
]
n = len(cards)
gap = 0.25
w = (12.1 - gap * (n - 1)) / n
card_top, card_h = 4.8, 1.55
for i, (name, quant, logo, hl) in enumerate(cards):
    x = 0.6 + i * (w + gap)
    sh = s.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(x),
        Inches(card_top),
        Inches(w),
        Inches(card_h),
    )
    sh.fill.solid()
    sh.fill.fore_color.rgb = LIGHT if hl else PALE
    if hl:
        sh.line.color.rgb = BLUE
        sh.line.width = Pt(2.5)
    else:
        sh.line.fill.background()
    logo_path, aspect = normalized_logo(logo)
    logo_w, logo_h = logo_size(aspect)
    s.shapes.add_picture(
        str(logo_path),
        Inches(x + (w - logo_w) / 2),
        Inches(card_top + 0.12 + (0.5 - logo_h) / 2),
        width=Inches(logo_w),
        height=Inches(logo_h),
    )
    tbox = s.shapes.add_textbox(
        Inches(x), Inches(card_top + 0.62), Inches(w), Inches(0.85)
    )
    tf = tbox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = name
    r.font.size = Pt(12)
    r.font.bold = True
    r.font.color.rgb = BLUE if hl else DARK
    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    r2 = p2.add_run()
    r2.text = quant
    r2.font.size = Pt(10)
    r2.font.color.rgb = GRAY
set_notes(
    s,
    "Segway from the fixed-camera training pipeline. My scope: "
    "professional broadcast footage, three matches from Beijing "
    "2022 and Milano Cortina 2026. Ground truth: manual "
    "full-match review, 377 throws (125, 128, 124). Naive pass: "
    "precision 83.8%, recall 91.2%, F1 87.3% on the Beijing "
    "match with all 836 clips, after 7 prompt variants. "
    "Models: several local VLMs tested; we settled on "
    "Muse-Glimmer-1.5-30B (UD-Q4_K_XL) for all numbers: "
    "perfect precision on all matches, one recall miss in "
    "Milano, and fastest at ~15 min per full match with one "
    "replica per GPU in parallel.",
)

# --- Slide 2: pivot + pipeline --------------------------------------------
s = new_slide()
add_title(s, "From pixels to broadcast grammar")
add_heading(s, "First attempt: pixels", 0.6, 1.4, 5.9, size=15)
add_bullets(
    s,
    [
        "Track stone movement, skip clips where the house is visible",
        "One venue: 45 to 65% of clips skippable, 0 to 2 false skips",
        ("House color changes per Olympics; same-color boards trip the mask"),
    ],
    0.6,
    1.85,
    5.9,
    1.9,
    size=13,
)
add_heading(s, "Insight: broadcast grammar", 6.9, 1.4, 5.9, size=15)
add_bullets(
    s,
    [
        "Nearly every throw ends with a camera cut to the gliding stone",
        "Camera cuts do not care about venue colors",
    ],
    6.9,
    1.85,
    5.9,
    1.4,
    size=13,
)
s.shapes.add_picture(
    str(FIG / "pipeline_diagram.png"),
    Inches(0.37),
    Inches(3.95),
    width=Inches(12.6),
)
set_notes(
    s,
    "The pixel approach needed per-venue recalibration (house "
    "masks are venue-specific colors), so we pivoted to camera "
    "cuts: venue-independent broadcast grammar. Pipeline: "
    "pyscenedetect cuts, YOLO stone detector on the first "
    "frame of the new shot (fine-tuned model from the "
    "supervisor), two-tier confidence gate, overlap dedup, "
    "clip build. Contact sheets cut tokens; the green box on "
    "frame 10 helps the model find stones on same-color ice "
    "paint.",
)

# --- Slide 3: throw vs replay with full JSON ------------------------------
s = new_slide()
add_title(s, "Demo: throw vs. replay")
for x, sheet, json_name, head in [
    (0.6, "throw_c_001.jpg", "throw_c_001", "Throw"),
    (6.9, "replay_c_122.jpg", "replay_c_122", "Replay"),
]:
    add_heading(s, head, x, 1.3, 5.9, size=15)
    s.shapes.add_picture(
        str(SHEETS / sheet), Inches(x), Inches(1.72), width=Inches(5.85)
    )
    s.shapes.add_picture(
        str(json_panel_png(json_name)),
        Inches(x),
        Inches(3.3),
        width=Inches(5.85),
    )
set_notes(
    s,
    "Both sheets were hand-verified before the talk. Full "
    "model JSON shown; the throw panel uses Qwen4's wording "
    "(a touch clearer), the replay panel Muse. Throw: frames "
    "2-4 show the throwing position and release, frame 10 a "
    "lone gliding stone with no house visible. Replay: a "
    "silver Paralympic logo transition covers frame 9, a "
    "replay tell. Animated GIF versions of both clips are in "
    "media/gifs/ if a motion demo is wanted.",
)

# --- Slide 4: results ------------------------------------------------------
s = new_slide()
add_title(s, "Results")
s.shapes.add_picture(
    str(FIG / "funnel.png"), Inches(0.55), Inches(1.55), width=Inches(6.4)
)
s.shapes.add_picture(
    str(FIG / "llm_totals.png"), Inches(6.95), Inches(1.55), width=Inches(5.8)
)
box = s.shapes.add_textbox(
    Inches(0.6), Inches(5.35), Inches(12.1), Inches(0.7)
)
tf = box.text_frame
tf.word_wrap = True
run = tf.paragraphs[0].add_run()
run.text = "End to end: 97.9% of all 377 labeled throws."
run.font.size = Pt(14)
run.font.color.rgb = GRAY
set_notes(
    s,
    "Funnel: 377 labeled throws, 370 survive scenedetect "
    "(98.1%), the LLM finds 369. Recall denominator is "
    "scenedetect coverage per match; precision denominator is "
    "all model-yes clips. Totals with Muse: recall 369/370 "
    "(99.7%), precision 369/369 (100%). End to end 369/377 = "
    "97.9%. Per match, recall and precision: Beijing A "
    "125/125 and 125/125; Beijing B 118/118 and 118/118; "
    "Milano 126/127 and 126/126. One general threshold set "
    "across matches. Comparison chart on the right: naive "
    "consecutive-clip pass vs. the camera-cut pipeline; "
    "percentages only because the runs cover different clip "
    "totals. The naive run used Qwen3.8-27B and the pipeline "
    "Muse, so the gain is the pipeline; Muse is also the "
    "fastest model, and slide 5 shows the batching gain.",
)

# --- Slide 5: efficiency and cost ------------------------------------------
s = new_slide()
add_title(s, "Efficiency and cost")
s.shapes.add_picture(
    str(FIG / "clip_reduction.png"),
    Inches(0.55),
    Inches(1.5),
    width=Inches(6.4),
)
s.shapes.add_picture(
    str(FIG / "throughput.png"), Inches(6.95), Inches(1.5), width=Inches(5.8)
)
box = s.shapes.add_textbox(
    Inches(0.6), Inches(5.25), Inches(12.1), Inches(0.9)
)
tf = box.text_frame
tf.word_wrap = True
tf.margin_left = Emu(0)
run = tf.paragraphs[0].add_run()
run.text = (
    "Batched across 2 replicas, less than half the time: while "
    "one replica runs a long analysis, the other picks up "
    "several short requests"
)
run.font.size = Pt(13)
run.font.color.rgb = GRAY
p2 = tf.add_paragraph()
r2 = p2.add_run()
r2.text = (
    "Gemini: the same batching idea at cloud scale (higher "
    "batch), but paid (~$0.75 USD per match)"
)
r2.font.size = Pt(13)
r2.font.color.rgb = GRAY
set_notes(
    s,
    "Candidate selection removes ~74% of clips per match. "
    "Right chart is the same Beijing match (221 clips) with "
    "Muse: a single instance took 42.9 min (elapsed_s 2574.2, "
    "concurrency 1); batched across the two replicas it took "
    "15.6 min (937.0 s, concurrency 4). Less than half, because "
    "while one replica is tied up in a long analysis, the other "
    "picks up several short requests in the meantime. Muse wins "
    "on speed as well as accuracy, so every number in this talk "
    "uses Muse. Cloud: Gemini applies the same batching idea at "
    "much higher batch size, roughly $0.75 USD per full match "
    "on Gemini 4 Hydrogen, expected similar or better than "
    "local.",
)

out = HERE / "slides.pptx"
prs.save(str(out))
print(f"wrote {out} with {len(prs.slides)} slides")
