#!/usr/bin/env python3
"""Re-run YOLO on the LAST frame of each clip dir and save annotated images.

Hallucination check for the stone detector: takes a parent dir of c_* clip
dirs (e.g. a cut_clips/ or cut_clips_any/ set), runs the YOLO model fresh on
each clip's last frame, and saves one annotated image per clip (boxes drawn)
to an output dir — browse them to see which detections land on nothing.

Examples:
  python yolo_frame_check.py runs/<run_dir>/cut_clips_any --device cuda
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import cv2


# experiments sit outside src/; make the pipeline modules importable.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stone_filter import DEFAULT_WEIGHTS, pin_cuda_gpu


# ultralytics ships no usable type info; match cosmos.py's pragmas
# pyright: reportExplicitAny=false
# pyright: reportAny=false
# pyright: reportUnknownVariableType=false
# pyright: reportUnknownMemberType=false
# pyright: reportUnknownArgumentType=false


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI flags for yolo_frame_check.py."""
    parser = argparse.ArgumentParser(
        description="YOLO boxes on the last frame of each clip dir.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(__doc__ or "").split("Examples:", 1)[-1],
    )
    parser.add_argument(
        "parent",
        help="dir containing c_* clip dirs (e.g. <run>/cut_clips_any)",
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
        help="minimum detection confidence (default 0.25)",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=32,
        help=(
            "frames per predict() call — ultralytics loads a whole list "
            "of image paths into ONE batch (its batch= kwarg is ignored "
            "for that source type), so we chunk the list ourselves; this "
            "caps VRAM use (default 32; lower it if you still OOM)"
        ),
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="inference device; auto = cuda if available (default auto)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        metavar="DIR",
        help=(
            "annotated-image output dir (default <parent>_yolo_last "
            "next to the parent)"
        ),
    )
    return parser.parse_args(argv)


def main() -> None:
    """Run YOLO on each clip's last frame and save annotated images."""
    args = parse_args()
    pin_cuda_gpu()
    parent = Path(args.parent).expanduser().resolve()
    if not parent.is_dir():
        msg = f"error: not a directory: {parent}"
        raise SystemExit(msg)
    clip_dirs = sorted(d for d in parent.glob("c_*") if d.is_dir())
    if not clip_dirs:
        msg = f"error: no c_* clip dirs under {parent}"
        raise SystemExit(msg)

    frames: list[tuple[str, Path]] = []
    for d in clip_dirs:
        fs = sorted(d.glob("frame_*.jpg"))
        if not fs:
            print(f"warning: {d.name} has no frame_*.jpg — skipped")
            continue
        frames.append((d.name, fs[-1]))

    out_dir = args.output_dir or parent.parent / (parent.name + "_yolo_last")
    out_dir.mkdir(parents=True, exist_ok=True)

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
        f"{len(frames)} last frames | {args.weights.name} on {device}"
        f" (batch {args.batch})"
    )
    t0 = time.monotonic()
    model = YOLO(str(args.weights))
    # Chunk manually: this ultralytics version routes a list of image
    # paths through LoadPilAndNumpy, which loads the ENTIRE list into one
    # batch and ignores batch= (989 frames ~ 55 GiB -> OOM).
    preds = []
    for i in range(0, len(frames), args.batch):
        chunk = [f for _n, f in frames[i : i + args.batch]]
        preds.extend(
            model.predict(
                chunk, conf=args.min_conf, device=device, verbose=False
            )
        )

    hist: Counter[int] = Counter()
    zero: list[str] = []
    for (name, _src), pred in zip(frames, preds, strict=True):
        img = pred.plot()  # pyright: ignore[reportAttributeAccessIssue]
        cv2.imwrite(str(out_dir / f"{name}.jpg"), img)
        boxes = pred.boxes  # pyright: ignore[reportAttributeAccessIssue]
        n = len(boxes) if boxes is not None else 0
        hist[n] += 1
        if n == 0:
            zero.append(name)

    elapsed = round(time.monotonic() - t0, 1)
    print(f"annotated images -> {out_dir}")
    print("box-count histogram over the last frames:")
    for n in sorted(hist):
        print(f"  {n:2d} box(es): {hist[n]:4d}")
    if zero:
        shown = ", ".join(zero[:50])
        more = " ..." if len(zero) > 50 else ""
        print(f"no-box frames ({len(zero)}): {shown}{more}")
    print(f"elapsed: {elapsed}s")


if __name__ == "__main__":
    main()
