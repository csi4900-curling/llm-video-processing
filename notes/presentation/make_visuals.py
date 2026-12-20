"""Generate the presentation visuals.

Run from the repo root:

    .venv/bin/python notes/presentation/make_visuals.py

Produces, under notes/presentation/:
    media/sheets/    throw + replay contact sheets copied from the run dirs
    media/verdicts/  the model's JSON verdict for each demo clip
    media/gifs/      throw + replay converted from the preview videos
    figures/         funnel, clip-reduction, LLM-totals, throughput and
                     pipeline charts
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib as mpl


mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
FIGURES = HERE / "figures"
SHEETS = HERE / "media" / "sheets"
GIFS = HERE / "media" / "gifs"
VERDICTS = HERE / "media" / "verdicts"

# Demo clips the user verified: c_001 is a clean throw, c_122 a clean
# replay. Per-clip verdict source: the throw reads a touch better in
# Qwen4's words; the replay panel showcases Muse.
DEMO_CLIPS = {"throw_c_001": "c_001", "replay_c_122": "c_122"}
DEMO_PREFER = {"throw_c_001": "Qwen4", "replay_c_122": "Muse"}


def milano_run() -> Path:
    """The single December Milano run directory."""
    runs = [d for d in (REPO / "runs").glob("*20261204*") if "Gold" in d.name]
    if len(runs) != 1:
        sys.exit(f"expected exactly one Milano Dec run, found {runs}")
    return runs[0]


def latest_results(run: Path, prefer: str = "Muse") -> Path:
    """Newest results JSON in the run, preferring the model name."""
    files = sorted(run.glob(f"results_*{prefer}*.json"))
    if not files:
        files = sorted(run.glob("results_*.json"))
    if not files:
        sys.exit(f"no results files in {run}")
    return files[-1]


def copy_sheets(run: Path) -> dict[str, dict]:
    """Copy the two contact sheets and extract their verdicts."""
    verdicts: dict[str, dict] = {}
    for out_name, clip in DEMO_CLIPS.items():
        src = run / "cut_clips_final" / clip / "sheet.jpg"
        shutil.copyfile(src, SHEETS / f"{out_name}.jpg")
        with latest_results(run, prefer=DEMO_PREFER[out_name]).open() as f:
            results = json.load(f)["results"]
        r = next(
            r for r in results if Path(r["clip"].rstrip("/")).name == clip
        )
        verdicts[out_name] = {
            "clip": clip,
            "is_curling_throw": r["is_curling_throw"],
            "confidence": r.get("confidence"),
            "reason": r.get("reason"),
            "description": r.get("description"),
        }
        with (VERDICTS / f"{out_name}.json").open("w") as f:
            json.dump(verdicts[out_name], f, indent=2)
    return verdicts


def make_gifs(run: Path) -> None:
    """Convert each demo clip's full preview video to a GIF.

    Source is cut_clips_final/.preview/<clip>.mp4, the GUI preview cut
    from the source video (1080p50, ~10 s). Downsampled to 10 fps at
    960 px wide.
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        sys.exit("ffmpeg not found on PATH")
    for out_name, clip in DEMO_CLIPS.items():
        src = run / "cut_clips_final" / ".preview" / f"{clip}.mp4"
        if not src.is_file():
            sys.exit(
                f"missing preview {src}; build it with src/preview_clips.py"
            )
        vf = (
            "fps=10,scale=960:-2:flags=lanczos,split[s0][s1];"
            "[s0]palettegen=max_colors=128[p];"
            "[s1][p]paletteuse=dither=bayer:bayer_scale=5"
        )
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-i",
                str(src),
                "-vf",
                vf,
                "-loop",
                "0",
                str(GIFS / f"{out_name}.gif"),
            ],
            check=True,
            capture_output=True,
        )


def funnel_chart() -> None:
    """Labeled throws surviving scenedetect and the LLM, with ratios."""
    stages = [
        ("Labeled throws", 377, ""),
        ("Survive scenedetect", 370, "98.1% of labeled"),
        ("Found by LLM", 369, "99.7% of those"),
    ]
    fig, ax = plt.subplots(figsize=(9, 4), dpi=200)
    names = [s[0] for s in stages][::-1]
    counts = [s[1] for s in stages][::-1]
    notes = [s[2] for s in stages][::-1]
    colors = ["#5B8C5A", "#4878A8", "#8FA8C8"]
    bars = ax.barh(names, counts, color=colors, height=0.6)
    for bar, count, note in zip(bars, counts, notes, strict=True):
        label = f"{count}" + (f"  ({note})" if note else "")
        ax.text(
            bar.get_width() + 3,
            bar.get_y() + bar.get_height() / 2,
            label,
            va="center",
            fontsize=12,
        )
    ax.set_xlim(0, 520)
    ax.set_xlabel("Clips", fontsize=11)
    ax.set_title("Throw detection funnel, three matches", fontsize=13)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=11)
    fig.tight_layout()
    fig.savefig(FIGURES / "funnel.png")
    plt.close(fig)


def clip_reduction_chart() -> None:
    """10 s clips per match versus the kept candidates, with removal %."""
    matches = ["Beijing 2022 A", "Beijing 2022 B", "Milano Cortina 2026"]
    originals = [836, 870, 912]
    candidates = [221, 242, 226]
    x = range(len(matches))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=200)
    b1 = ax.bar(
        [i - width / 2 for i in x],
        originals,
        width,
        label="10 s clips",
        color="#8FA8C8",
    )
    b2 = ax.bar(
        [i + width / 2 for i in x],
        candidates,
        width,
        label="Candidates kept",
        color="#4878A8",
    )
    for bars in (b1, b2):
        ax.bar_label(bars, padding=2, fontsize=10)
    for i, (o, c) in enumerate(zip(originals, candidates, strict=True)):
        ax.text(
            i,
            max(o, c) * 1.09,
            f"-{round(100 * (1 - c / o))}%",
            ha="center",
            fontsize=11,
            color="#B05045",
        )
    ax.set_ylim(0, max(originals) * 1.2)
    ax.set_xticks(list(x), matches, fontsize=11)
    ax.set_ylabel("Clips per match", fontsize=11)
    ax.set_title("Candidate selection removes ~74% of clips", fontsize=13)
    ax.legend(
        fontsize=10,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=2,
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "clip_reduction.png")
    plt.close(fig)


def llm_totals_chart() -> None:
    """Naive consecutive-clip pass vs. the camera-cut pipeline.

    Percentages only: the naive run covered one match's 836 clips while
    the pipeline run covers three matches, so the denominators differ.
    """
    metrics = ["Recall", "Precision"]
    naive = [91.2, 83.8]
    pipeline = [99.7, 100.0]
    x = range(len(metrics))
    width = 0.36
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=200)
    b1 = ax.bar(
        [i - width / 2 for i in x],
        naive,
        width,
        label="Consecutive clips (naive)",
        color="#B0BEC5",
    )
    b2 = ax.bar(
        [i + width / 2 for i in x],
        pipeline,
        width,
        label="Camera-cut pipeline",
        color="#4878A8",
    )
    for bars in (b1, b2):
        ax.bar_label(bars, fmt="%.1f%%", padding=2, fontsize=11)
    ax.set_ylim(0, 112)
    ax.set_xticks(list(x), metrics, fontsize=12)
    ax.set_ylabel("Percent", fontsize=11)
    ax.set_title(
        "LLM classification: consecutive clips vs. camera-cut pipeline",
        fontsize=13,
        pad=20,
    )
    ax.legend(
        fontsize=10,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=2,
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "llm_totals.png")
    plt.close(fig)


def throughput_chart() -> None:
    """Muse on one match: single instance vs batched replicas.

    Wall-clock elapsed_s from the Beijing match results JSONs:
    2574.2 s at concurrency 1 versus 937.0 s with one GGUF
    replica per GPU. Slightly shorter than 7.5x4.5 so its
    bottom aligns with the clip-reduction chart on the slide.
    """
    modes = ["Single instance", "Batched, 2 replicas"]
    minutes = [43, 16]
    fig, ax = plt.subplots(figsize=(7.5, 4.1), dpi=200)
    bars = ax.barh(modes[::-1], minutes[::-1], color="#4878A8", height=0.6)
    for bar, m in zip(bars, minutes[::-1], strict=True):
        ax.text(
            bar.get_width() + 1.5,
            bar.get_y() + bar.get_height() / 2,
            f"~{m} min",
            va="center",
            fontsize=11,
        )
    ax.set_xlim(0, 60)
    ax.set_xlabel("Minutes per full match", fontsize=11)
    ax.set_title("Muse throughput: single vs batched", fontsize=13)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=11)
    fig.tight_layout()
    fig.savefig(FIGURES / "throughput.png")
    plt.close(fig)


def pipeline_diagram() -> None:
    """The seven-stage throw-detection pipeline as a flow diagram."""
    stages = [
        ("Broadcast\nvideo", "~2.5 h per match"),
        ("Camera-cut\ndetection", "pyscenedetect"),
        ("YOLO\nstone gate", "two-tier\nconfidence"),
        ("Clip build", "cut frame\n+ 9 s before"),
        ("Contact sheet", "10 frames\n+ detector box"),
        ("LLM\nclassification", "yes/no\n+ confidence"),
        ("Throw\nverdict", "~99.9% F1"),
    ]
    n = len(stages)
    fig_w, fig_h = 16, 3.4
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=200)
    ax.set_xlim(0, n)
    ax.set_ylim(0, 1)
    ax.axis("off")
    box_w, box_h = 0.78, 0.52
    y = 0.24
    face = "#DCE6F1"
    edge = "#4878A8"
    for i, (title, sub) in enumerate(stages):
        x = i + (1 - box_w) / 2
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                box_w,
                box_h,
                boxstyle="round,pad=0.02,rounding_size=0.06",
                facecolor=face,
                edgecolor=edge,
                linewidth=1.4,
            )
        )
        ax.text(
            i + 0.5,
            y + box_h * 0.68,
            title,
            ha="center",
            va="center",
            fontsize=11.5,
            fontweight="bold",
            color="#1F3864",
        )
        ax.text(
            i + 0.5,
            y + box_h * 0.28,
            sub,
            ha="center",
            va="center",
            fontsize=9.5,
            color="#444444",
        )
        if i < n - 1:
            ax.add_patch(
                FancyArrowPatch(
                    (i + 0.5 + box_w / 2 + 0.02, y + box_h / 2),
                    (i + 1 + (1 - box_w) / 2 - 0.04, y + box_h / 2),
                    arrowstyle="-|>",
                    mutation_scale=16,
                    color=edge,
                    linewidth=1.6,
                )
            )
    fig.tight_layout()
    fig.savefig(FIGURES / "pipeline_diagram.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Regenerate every figure, sheet, verdict and GIF."""
    for d in (FIGURES, SHEETS, GIFS, VERDICTS):
        d.mkdir(parents=True, exist_ok=True)
    run = milano_run()
    verdicts = copy_sheets(run)
    make_gifs(run)
    funnel_chart()
    clip_reduction_chart()
    llm_totals_chart()
    throughput_chart()
    pipeline_diagram()
    for name, v in verdicts.items():
        print(f"{name}: yes={v['is_curling_throw']} conf={v['confidence']}")
    print("done")


if __name__ == "__main__":
    main()
