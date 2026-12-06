#!/usr/bin/env python3
"""YOLO confidence test for the camera-cut stone gate.

The stone detector confuses the broadcast scoreboard with stones on the
Milano footage (scoreboard boxes ~0.78 conf, true top-view stones
~0.90). This script re-runs YOLO on every camera-cut frame recorded in
cut_probe.json and saves each box's confidence to <run>/cut_box_conf.json,
then reports how many clips each high-confidence gate variant would keep:

  a cut is kept when the first frame of its new shot has >= 1 stone box
  with conf >= --high-conf (default 0.85), capped at max 1 / 2 / 3 /
  unlimited such boxes.

The saved confidences let all variants be re-scored offline afterwards
(no GPU pass) — see cut_conf_frames.py for the annotated frames where
the variants disagree, for manual verification.

Examples:
  python cut_conf_test.py runs/<run_dir> --device cuda
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from cut_stone_probe import load_boxes
from stone_filter import DEFAULT_WEIGHTS, pin_cuda_gpu
from throw_windows import clip_num


# ultralytics ships no usable type info; match cosmos.py's pragmas
# pyright: reportExplicitAny=false
# pyright: reportAny=false
# pyright: reportUnknownVariableType=false
# pyright: reportUnknownMemberType=false
# pyright: reportUnknownArgumentType=false


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI flags for cut_conf_test.py."""
    parser = argparse.ArgumentParser(
        description="Score cut frames by YOLO box confidence.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(__doc__ or "").split("Examples:", 1)[-1],
    )
    parser.add_argument(
        "run_dir", help="preprocessing run dir (frames + cut_probe.json)"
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
        "--high-conf",
        type=float,
        default=0.85,
        help="confidence that counts as a real stone (default 0.85)",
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
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Re-run YOLO on cut frames and score the high-conf gate variants."""
    args = parse_args(argv)
    pin_cuda_gpu()
    run_dir = Path(args.run_dir).resolve()
    boxes, fps = load_boxes(run_dir)
    by_num = {clip_num(k): k for k in boxes}

    probe_path = run_dir / "cut_probe.json"
    if not probe_path.is_file():
        msg = f"error: {probe_path} not found — run cut_stone_probe.py first"
        raise SystemExit(msg)
    doc = json.loads(probe_path.read_text(encoding="utf-8"))
    if (doc.get("config") or {}).get("fps") != fps:
        msg = f"error: probe was made at a different fps than {fps}"
        raise SystemExit(msg)

    # (cut time s, absolute frame, source file) for every detected cut
    items: list[tuple[float, int, Path]] = []
    skipped = 0
    for row in doc["cuts"]:
        t, a = float(row["t"]), int(row["frame"])
        key = by_num.get((a - 1) // (10 * fps))
        if key is None:
            skipped += 1
            continue
        f = (a - 1) % (10 * fps) + 1
        src = run_dir / key / f"frame_{f:04d}.jpg"
        if not src.is_file():
            skipped += 1
            continue
        items.append((t, a, src))
    if skipped:
        print(f"warning: {skipped} cuts without a readable frame — skipped")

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
        f"{len(items)} cut frames | {args.weights.name} on {device}"
        f" (batch {args.batch}, min-conf {args.min_conf:g})"
    )
    t0 = time.monotonic()
    model = YOLO(str(args.weights))

    # Chunk manually: this ultralytics version routes a list of image
    # paths through LoadPilAndNumpy, which loads the ENTIRE list into one
    # batch and ignores batch= (hundreds of frames -> OOM).
    results = []
    for i in range(0, len(items), args.batch):
        chunk = [src for _t, _a, src in items[i : i + args.batch]]
        results.extend(
            model.predict(
                chunk, conf=args.min_conf, device=device, verbose=False
            )
        )
        # "[done/total]" so the GUI can route it to its progress bar
        done = min(i + args.batch, len(items))
        print(f"[{done}/{len(items)}] cut frames scored", end="\r")
    print()

    cuts: list[dict[str, object]] = []
    hc_counts: list[int] = []
    for (t, a, _src), pred in zip(items, results, strict=True):
        b = pred.boxes  # pyright: ignore[reportAttributeAccessIssue]
        if b is None or len(b) == 0:
            boxes_out: list[list[float]] = []
        else:
            xyxy = [[float(v) for v in box] for box in b.xyxy.tolist()]
            confs = [float(c) for c in b.conf.tolist()]
            boxes_out = [[c, *box] for c, box in zip(confs, xyxy, strict=True)]
        hc = sum(1 for box in boxes_out if box[0] >= args.high_conf)
        hc_counts.append(hc)
        cuts.append({"t": t, "frame": a, "boxes": boxes_out})

    out_path = run_dir / "cut_box_conf.json"
    out_path.write_text(
        json.dumps(
            {
                "config": {
                    "weights": str(args.weights),
                    "min_conf": args.min_conf,
                    "high_conf": args.high_conf,
                    "fps": fps,
                    "n_cuts": len(cuts),
                },
                "cuts": cuts,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    elapsed = round(time.monotonic() - t0, 1)
    one_stone = sum(1 for row in doc["cuts"] if row["one_stone"])
    any_stone = sum(1 for row in doc["cuts"] if int(row["boxes"][0]) >= 1)
    print(f"\n{len(cuts)} cut frames scored | elapsed {elapsed}s")
    print(
        f"baseline (frame_boxes.json): one-stone {one_stone} / "
        f"any-stone {any_stone}"
    )
    print(f"high-conf gate (conf >= {args.high_conf:g}, at least 1):")
    for label, cap in (
        ("max 1", 1),
        ("max 2", 2),
        ("max 3", 3),
        ("unlimited", 0),
    ):
        kept = sum(
            1 for hc in hc_counts if hc >= 1 and (cap == 0 or hc <= cap)
        )
        print(f"  {label:<10}: {kept}")
    print(f"results -> {out_path}")


if __name__ == "__main__":
    main()
