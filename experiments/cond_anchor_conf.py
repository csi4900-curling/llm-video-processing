#!/usr/bin/env python3
"""YOLO confidence on condensed clip anchors.

Companion to cut_box_conf.json (which scores camera-cut frames): reads
<run>/condensed/manifest.json, maps every anchor_global_frame to its
dense-grid frame file, re-runs YOLO at --min-conf (default 0.25 so
~0.78 scoreboard boxes are captured), and saves each box's confidence
to <run>/cond_anchor_conf.json.

Used to pick a confidence rule for MERGING condensed clips into the
cut-based sets: only anchors that actually show a stone should be added.
The summary prints how many anchors have their best box above 0.70 /
0.75 / 0.80 / 0.85, lists zero-box anchors, and --show prints the full
box list of specific clips (e.g. the SWE no-camera-change covers).

Examples:
  python cond_anchor_conf.py runs/<run_dir> --device cpu
  python cond_anchor_conf.py runs/<run_dir> --show c_015 c_025
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path


# experiments sit outside src/; make the pipeline modules importable.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cut_stone_probe import load_boxes
from stone_filter import DEFAULT_WEIGHTS, pin_cuda_gpu
from throw_windows import clip_num


# ultralytics ships no usable type info; match cosmos.py's pragmas
# pyright: reportExplicitAny=false
# pyright: reportAny=false
# pyright: reportUnknownVariableType=false
# pyright: reportUnknownMemberType=false
# pyright: reportUnknownArgumentType=false


@dataclass
class AnchorScore:
    """One scored condensed anchor (clip name, time, frame, boxes)."""

    clip: str
    t: float
    frame: int
    boxes: list[list[float]]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI flags for cond_anchor_conf.py."""
    parser = argparse.ArgumentParser(
        description="Score condensed anchor frames by YOLO confidence.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(__doc__ or "").split("Examples:", 1)[-1],
    )
    parser.add_argument(
        "run_dir",
        help="preprocessing run dir (frames + condensed/manifest.json)",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_WEIGHTS,
        help=f"YOLO weights file (default {DEFAULT_WEIGHTS})",
    )
    parser.add_argument(
        "--min-conf",
        type=float,
        default=0.25,
        help=(
            "detection floor — keep low-confidence boxes too, so the "
            "~0.78 scoreboard detections are visible in the saved data "
            "(default 0.25)"
        ),
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="inference device; auto = cuda if available (default auto)",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=32,
        help=(
            "frames per predict() call — ultralytics loads a whole list "
            "of image paths into ONE batch, so the list is chunked "
            "manually to cap VRAM (default 32)"
        ),
    )
    parser.add_argument(
        "--show",
        nargs="*",
        default=[],
        metavar="CLIP",
        help="print the full box list of these clips (e.g. c_015)",
    )
    return parser.parse_args(argv)


def main() -> None:
    """Score every condensed anchor frame and save per-box confidences."""
    args = parse_args()
    pin_cuda_gpu()
    run_dir = Path(args.run_dir).resolve()
    boxes, fps = load_boxes(run_dir)
    by_num = {clip_num(k): k for k in boxes}

    man_path = run_dir / "condensed" / "manifest.json"
    if not man_path.is_file():
        msg = f"error: {man_path} not found — run condensed.py first"
        raise SystemExit(msg)
    man = json.loads(man_path.read_text(encoding="utf-8"))

    items: list[tuple[str, float, int, Path]] = []
    skipped = 0
    for w in man["windows"]:
        a = int(w["anchor_global_frame"])
        key = by_num.get((a - 1) // (10 * fps))
        if key is None:
            skipped += 1
            continue
        f = (a - 1) % (10 * fps) + 1
        src = run_dir / key / f"frame_{f:04d}.jpg"
        if not src.is_file():
            skipped += 1
            continue
        items.append((w["clip"], (a - 1) / fps, a, src))
    if skipped:
        print(f"warning: {skipped} anchors without a readable frame")

    try:
        from ultralytics import YOLO  # noqa: PLC0415
    except ImportError as e:
        msg = (
            f"error: ultralytics is not installed ({e}) — "
            "install with: uv pip install ultralytics"
        )
        raise SystemExit(msg) from e
    if not args.weights.is_file():
        msg = f"error: weights not found: {args.weights}"
        raise SystemExit(msg)

    device = args.device
    if device == "auto":
        import torch  # noqa: PLC0415

        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(
        f"{len(items)} anchor frames | {args.weights.name} on {device}"
        f" (batch {args.batch}, min-conf {args.min_conf:g})"
    )
    t0 = time.monotonic()
    model = YOLO(str(args.weights))

    # Chunk manually: this ultralytics version routes a list of image
    # paths through LoadPilAndNumpy, which loads the ENTIRE list into one
    # batch and ignores batch= (hundreds of frames -> OOM).
    results = []
    for i in range(0, len(items), args.batch):
        chunk = [src for *_rest, src in items[i : i + args.batch]]
        results.extend(
            model.predict(
                chunk, conf=args.min_conf, device=device, verbose=False
            )
        )

    clips: list[AnchorScore] = []
    for (name, t, a, _src), pred in zip(items, results, strict=True):
        b = pred.boxes  # pyright: ignore[reportAttributeAccessIssue]
        if b is None or len(b) == 0:
            boxes_out: list[list[float]] = []
        else:
            xyxy = [[float(v) for v in box] for box in b.xyxy.tolist()]
            confs = [float(c) for c in b.conf.tolist()]
            boxes_out = [[c, *box] for c, box in zip(confs, xyxy, strict=True)]
        clips.append(AnchorScore(name, t, a, boxes_out))

    out_path = run_dir / "cond_anchor_conf.json"
    out_path.write_text(
        json.dumps(
            {
                "config": {
                    "weights": str(args.weights),
                    "min_conf": args.min_conf,
                    "fps": fps,
                    "n_clips": len(clips),
                },
                "clips": [
                    {
                        "clip": c.clip,
                        "t": c.t,
                        "frame": c.frame,
                        "boxes": c.boxes,
                    }
                    for c in clips
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    elapsed = round(time.monotonic() - t0, 1)
    best = [max((box[0] for box in c.boxes), default=0.0) for c in clips]
    print(f"\n{len(clips)} anchor frames scored | elapsed {elapsed}s")
    for band in (0.70, 0.75, 0.80, 0.85):
        n = sum(1 for v in best if v >= band)
        print(f"  best box conf >= {band:g}: {n:3d}/{len(clips)}")
    zeros = [c.clip for c in clips if not c.boxes]
    print(
        f"zero-box anchors ({len(zeros)}): "
        f"{', '.join(zeros) if zeros else 'none'}"
    )
    by_name = {c.clip: c for c in clips}
    for name in args.show:
        c = by_name.get(name)
        if c is None:
            print(f"  {name}: not found")
            continue
        bs = ", ".join(f"{box[0]:.3f}" for box in c.boxes) or "no boxes"
        print(f"  {c.clip} (t={c.t:.1f}s): {bs}")
    print(f"results -> {out_path}")


if __name__ == "__main__":
    main()
