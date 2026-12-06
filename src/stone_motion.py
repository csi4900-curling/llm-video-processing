#!/usr/bin/env python3
"""Standalone stone-MOTION prefilter experiment (TODO.md P0, candidate A2).

Extends stone_filter.py: instead of only asking "is a stone visible?", it
tracks YOLO box centroids between consecutive frames and asks "is a stone
MOVING?". A shot always has a gliding-stone phase, so clips where every
stone is static (house views, player close-ups, setup time) can also be
skipped.

Known caveat (why the rule matrix uses clip neighborhoods): clips are fixed
10 s windows with no overlap, so the release itself can fall in the last
second of a clip while the glide shows up in the next one. Rule R3 therefore
keeps a clip when motion is detected in it OR in its immediate neighbors —
the user's "motion -> keep clip before and after" idea.

Why static scenes false-positive, and the fix: per-frame YOLO boxes carry no
stable identity. In a static scene with clustered similar objects (racked
stones side by side) or low-conf detections, the box for "a stone" can land
on a NEIGHBOR between frames — a centroid jump of roughly one inter-stone
gap (~80-107px here) that looks like motion. Broadcast cuts add the same
signature. The fix targets this at the motion level rather than chasing
individual detection artifacts: a real glide is SUSTAINED (many consecutive
1 s pairs) and DIRECTIONAL (net displacement ≈ total path, it travels down
the sheet), whereas an identity hop is brief and oscillates around a spot.
So stone_moving requires a run of >= --min-pairs CONSECUTIVE moving pairs
whose straightness (|net|/path) is >= --min-straight. A global camera shift
is also subtracted when all stones move ~equally.

Also note: a moving stone is NOT proof of a throw (end cleanup, stowing or
adjusting stones also move). The motion rules only generate candidates; the
LLM still judges them.

Frames must be at full extraction density — do not subsample (--max-frames
is intentionally absent): motion needs consecutive 1 s-apart frames.

Examples:
  python stone_motion.py runs/<run_dir> --device cuda   # full match
  python stone_motion.py runs/<run_dir> --clips clip_001,clip_002
  python stone_motion.py runs/<run_dir> --min-px 5 --min-pairs 2
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable

import vp_common as vpc
from stone_filter import (
    DEFAULT_WEIGHTS,
    clip_key,
    pin_cuda_gpu,
    read_labels,
    select_clips,
)


# ultralytics ships no usable type info; match cosmos.py's pragmas
# pyright: reportExplicitAny=false
# pyright: reportAny=false
# pyright: reportUnknownVariableType=false
# pyright: reportUnknownMemberType=false
# pyright: reportUnknownArgumentType=false

OUTPUT_FILENAME = "stone_motion.json"


def match_motion(
    prev: list[tuple[float, float]],
    cur: list[tuple[float, float]],
    max_link: float,
) -> tuple[float, float, float]:
    """Greedy nearest-centroid matching between two frames' box centroids.

    Returns (dx, dy, residual): the displacement vector of the MOST
    displaced matched stone after removing any global camera shift, plus its
    magnitude. A cut or pan moves every stone ~equally; when all matched
    displacements are similar in size, the component-wise median is
    subtracted first so only relative motion remains. Pairs farther apart
    than max_link are dropped (hard cut / re-appearance). Returns zeros
    when nothing matched.

    Note: this cannot tell a real glide from an identity hop between two
    adjacent racked stones — both look like "one stone jumped". clip_metrics
    disambiguates with the straightness test.
    """
    used: set[int] = set()
    dvecs: list[tuple[float, float]] = []
    for px, py in prev:
        best_j = -1
        best_dx = 0.0
        best_dy = 0.0
        best_d = max_link
        for j, (cx, cy) in enumerate(cur):
            if j in used:
                continue
            dx = cx - px
            dy = cy - py
            d = math.hypot(dx, dy)
            if d < best_d:
                best_j, best_dx, best_dy, best_d = j, dx, dy, d
        if best_j >= 0:
            used.add(best_j)
            dvecs.append((best_dx, best_dy))
    if not dvecs:
        return 0.0, 0.0, 0.0
    mags = [math.hypot(dx, dy) for dx, dy in dvecs]
    # A camera cut/pan moves EVERY stone substantially; only then is the
    # component-wise median a valid global shift to subtract. If any stone
    # barely moved, the displacements are relative (real motion or an
    # identity hop) and are kept as-is for the straightness test.
    if len(dvecs) >= 2 and min(mags) > 0.3 * max(mags):
        mdx = statistics.median(dx for dx, _ in dvecs)
        mdy = statistics.median(dy for _, dy in dvecs)
        dvecs = [(dx - mdx, dy - mdy) for dx, dy in dvecs]
    best_dx, best_dy = max(dvecs, key=lambda v: math.hypot(v[0], v[1]))
    return best_dx, best_dy, math.hypot(best_dx, best_dy)


def clip_metrics(
    frame_boxes: list[list[tuple[float, float]]],
    min_pairs: int,
    min_px: float,
    max_link: float,
    min_straight: float,
) -> dict:
    """Aggregate per-frame box centroids into the clip's motion metrics.

    A frame pair counts as moving when its most-displaced stone moved at
    least min_px (after global-shift removal). stone_moving requires a run
    of >= min_pairs CONSECUTIVE moving pairs that also travels in a
    consistent direction: |net displacement| / path length >= min_straight.

    Why straightness: the primary false-positive source is identity hopping
    between adjacent racked stones (or camera-cut jumps), where a detection
    "teleports" by one inter-stone gap and back — large per-pair
    displacements that oscillate around a spot. A real glide instead travels
    steadily down the sheet for seconds, so its run is long AND straight.
    """
    moving_pairs = 0
    max_disp = 0.0
    first_moving: int | None = None
    last_moving: int | None = None
    runs: list[tuple[int, float]] = []
    pair_residuals: list[float] = []
    run_len = 0
    net_x = 0.0
    net_y = 0.0
    path = 0.0
    for i in range(1, len(frame_boxes)):
        dx, dy, resid = match_motion(
            frame_boxes[i - 1], frame_boxes[i], max_link
        )
        max_disp = max(max_disp, resid)
        pair_residuals.append(round(resid, 1))
        if resid >= min_px:
            moving_pairs += 1
            run_len += 1
            net_x += dx
            net_y += dy
            path += resid
            if first_moving is None:
                first_moving = i
            last_moving = i
        elif run_len:
            runs.append((run_len, math.hypot(net_x, net_y) / path))
            run_len, net_x, net_y, path = 0, 0.0, 0.0, 0.0
    if run_len:
        runs.append((run_len, math.hypot(net_x, net_y) / path))
    stone_moving = any(
        length >= min_pairs and straight >= min_straight
        for length, straight in runs
    )
    best_run = max(runs, key=lambda r: r[0]) if runs else (0, 0.0)
    return {
        "has_stone": any(fb for fb in frame_boxes),
        "n_frames": len(frame_boxes),
        "stone_moving": stone_moving,
        "n_moving_pairs": moving_pairs,
        "best_run_len": best_run[0],
        "best_run_straight": round(best_run[1], 2),
        "max_disp_px": round(max_disp, 1),
        "first_moving_frame": first_moving,
        "last_moving_frame": last_moving,
        # Full run list + per-pair residuals so gate thresholds
        # (min_pairs / min_straight) can be re-tuned offline from the
        # saved JSON without another GPU pass.
        "runs": [[length, round(straight, 3)] for length, straight in runs],
        "pair_residuals": pair_residuals,
    }


def evaluate_rules(
    labels: dict[str, bool], order: list[str], res: dict[str, dict]
) -> dict[str, dict]:
    """Compute skip/false-skip stats for each prefilter rule variant.

    A rule "skips" a clip when it is safe to not send it to the LLM. False
    skips (labeled throws that get skipped) must be 0 before any rule is
    trusted. R3's neighborhood only means something with contiguous clip
    coverage; see the subset warning in main().
    """
    n = len(order)
    idx = {k: i for i, k in enumerate(order)}

    def neighbor_motion(k: str) -> bool:
        i = idx[k]
        return any(
            res[order[j]]["stone_moving"]
            for j in (i - 1, i, i + 1)
            if 0 <= j < n
        )

    rules: dict[str, Callable[[str], bool]] = {
        "R1_visibility": lambda k: not res[k]["has_stone"],
        "R2_clip_motion": lambda k: (
            not res[k]["has_stone"] or not res[k]["stone_moving"]
        ),
        "R3_neighbor_motion": lambda k: (
            not res[k]["has_stone"] or not neighbor_motion(k)
        ),
    }
    out: dict[str, dict] = {}
    for name, skip_fn in rules.items():
        skipped = [k for k in order if skip_fn(k)]
        false = [k for k in skipped if labels.get(k)]
        out[name] = {
            "n_skipped": len(skipped),
            "skip_rate_pct": round(100 * len(skipped) / n, 1) if n else 0.0,
            "false_skips": false,
        }
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the stone motion experiment."""
    parser = argparse.ArgumentParser(
        description=(
            "YOLO stone-motion prefilter experiment (TODO.md P0, A2)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(__doc__ or "").split("Examples:", 1)[-1],
    )
    parser.add_argument(
        "run_dir",
        help="preprocessing run dir (folder of clip_NNN/ with frames)",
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
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="inference device; auto = cuda if available (default auto)",
    )
    parser.add_argument(
        "--min-px",
        type=float,
        default=8.0,
        help=(
            "centroid displacement (px) that counts as stone motion between "
            "two 1 s-apart frames (default 8)"
        ),
    )
    parser.add_argument(
        "--max-link",
        type=float,
        default=150.0,
        help=(
            "maximum centroid jump matched as the same stone; larger jumps "
            "are treated as camera cuts (default 150)"
        ),
    )
    parser.add_argument(
        "--min-pairs",
        type=int,
        default=2,
        help=(
            "longest run of CONSECUTIVE moving frame pairs required for "
            "stone_moving (default 2); isolated spikes from camera cuts do "
            "not count"
        ),
    )
    parser.add_argument(
        "--min-straight",
        type=float,
        default=0.5,
        help=(
            "minimum |net displacement|/path-length for a moving run to "
            "count (default 0.5). Rejects identity hops between adjacent "
            "racked stones, which jump back and forth around a spot"
        ),
    )
    parser.add_argument(
        "--clips",
        default=None,
        help="comma-separated clip keys to test (overrides other selection)",
    )
    parser.add_argument(
        "--exclude",
        default=None,
        help=(
            "comma-separated clip keys to ignore entirely (not tested and "
            "not counted in the label comparison) — e.g. intro-animation "
            "clips that are labeled throws for the LLM but are not real "
            "game play"
        ),
    )
    parser.add_argument(
        "--labeled-throws",
        action="store_true",
        help="only test clips labeled as throws in labels.json",
    )
    parser.add_argument(
        "--nonthrow-sample",
        type=int,
        default=None,
        metavar="N",
        help="add a reproducible random sample of N non-labeled clips",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="only test the first N selected clips",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        metavar="FILE",
        help=f"results JSON path (default <run_dir>/{OUTPUT_FILENAME})",
    )
    parser.add_argument(
        "--save-boxes",
        action="store_true",
        help=(
            "also write per-frame YOLO boxes (xyxy) to "
            "<run_dir>/frame_boxes.json so downstream experiments "
            "(e.g. shot-aligned windows) can run offline without another "
            "GPU pass"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="list clips/frames and resolved settings; do not load the model",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Track stones between frames and evaluate prefilter rule variants."""
    args = parse_args(argv)
    pin_cuda_gpu()

    run_dir = Path(args.run_dir).expanduser()
    if not run_dir.is_dir():
        sys.exit(f"error: not a directory: {run_dir}")
    all_clips = vpc.find_videos(run_dir)
    if not all_clips:
        sys.exit(f"error: no video files under {run_dir}")

    labels = read_labels(run_dir)
    clips = select_clips(all_clips, args, labels)
    excluded: set[str] = set()
    if args.exclude:
        excluded = {c.strip() for c in args.exclude.split(",") if c.strip()}
        clips = [c for c in clips if clip_key(c) not in excluded]
        labels = {k: v for k, v in labels.items() if k not in excluded}
        print(
            "excluded from test + label comparison: "
            f"{', '.join(sorted(excluded))}"
        )
    per_clip_frames: dict[str, list[Path]] = {}
    for c in clips:
        per_clip_frames[clip_key(c)] = vpc.find_frames(c.parent)
    n_frames = sum(len(f) for f in per_clip_frames.values())
    print(
        f"{len(clips)} clips, {n_frames} frames | "
        f"device={args.device} min_conf={args.min_conf:g} "
        f"min_px={args.min_px:g} max_link={args.max_link:g} "
        f"min_pairs={args.min_pairs}"
    )
    if args.dry_run:
        no_frames = [k for k, f in per_clip_frames.items() if not f]
        print("dry run — no model loaded")
        if no_frames:
            print(f"clips with NO extracted frames: {', '.join(no_frames)}")
        return

    try:
        from ultralytics import YOLO  # noqa: PLC0415
    except ImportError as e:
        sys.exit(
            f"error: ultralytics is not installed ({e}) — "
            "install with: uv pip install ultralytics"
        )
    if not args.weights.is_file():
        sys.exit(f"error: weights not found: {args.weights}")

    device = args.device
    if device == "auto":
        import torch  # noqa: PLC0415

        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"loading {args.weights.name} on {device} ...")

    t0 = time.monotonic()
    model = YOLO(str(args.weights))

    results: dict[str, dict] = {}
    box_store: dict[str, list[list[list[float]]]] | None = (
        {} if args.save_boxes else None
    )
    for i, c in enumerate(clips, 1):
        key = clip_key(c)
        frames = per_clip_frames[key]
        if not frames:
            results[key] = clip_metrics(
                [],
                args.min_pairs,
                args.min_px,
                args.max_link,
                args.min_straight,
            )
            print(f"[{i}/{len(clips)}] {key} -> ? (no extracted frames)")
            continue
        preds = model.predict(
            frames, conf=args.min_conf, device=device, verbose=False
        )
        frame_boxes: list[list[tuple[float, float]]] = []
        frame_xyxy: list[list[list[float]]] = []
        for pred in preds:
            boxes = pred.boxes  # pyright: ignore[reportAttributeAccessIssue]
            if boxes is None or len(boxes) == 0:
                frame_boxes.append([])
                frame_xyxy.append([])
                continue
            xyxy = [[float(v) for v in box] for box in boxes.xyxy.tolist()]
            frame_xyxy.append(xyxy)
            frame_boxes.append(
                [((x[0] + x[2]) / 2, (x[1] + x[3]) / 2) for x in xyxy]
            )
        if box_store is not None:
            box_store[key] = frame_xyxy
        rec = clip_metrics(
            frame_boxes,
            args.min_pairs,
            args.min_px,
            args.max_link,
            args.min_straight,
        )
        results[key] = rec
        if not rec["has_stone"]:
            mark = "no stone"
        elif rec["stone_moving"]:
            mark = (
                f"MOVING ({rec['best_run_len']} straight pairs, "
                f"max {rec['max_disp_px']:g}px)"
            )
        else:
            mark = (
                f"static (max {rec['max_disp_px']:g}px, "
                f"best run {rec['best_run_len']}"
                f"/{rec['best_run_straight']:g})"
            )
        print(f"[{i}/{len(clips)}] {key} -> {mark}")

    elapsed = round(time.monotonic() - t0, 1)
    order = [clip_key(c) for c in clips]
    rules = evaluate_rules(labels, order, results)
    print()
    if len(order) < len(all_clips):
        print(
            f"NOTE: subset run ({len(order)} of {len(all_clips)} clips) — "
            "R3 neighborhoods are only meaningful with contiguous coverage; "
            "run all clips for production numbers."
        )
    for name, st in rules.items():
        print(
            f"{name}: skip {st['n_skipped']}/{len(order)} "
            f"({st['skip_rate_pct']}%), false skips: {len(st['false_skips'])}"
        )
        if st["false_skips"]:
            print(f"  FALSE: {', '.join(st['false_skips'])}")
    print(
        f"elapsed: {elapsed}s ({len(results) / max(elapsed, 0.1):.2f} clips/s)"
    )

    out_path = args.output or run_dir / OUTPUT_FILENAME
    doc = {
        "run": {
            "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "weights": str(args.weights),
            "device": device,
            "min_conf": args.min_conf,
            "min_px": args.min_px,
            "max_link": args.max_link,
            "min_pairs": args.min_pairs,
            "save_boxes": args.save_boxes,
            "excluded": sorted(excluded),
            "n_clips": len(results),
            "elapsed_s": elapsed,
        },
        "rules": rules,
        "results": dict(sorted(results.items())),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"results -> {out_path}")
    if box_store is not None:
        boxes_path = run_dir / "frame_boxes.json"
        boxes_path.write_text(json.dumps(box_store), encoding="utf-8")
        print(f"per-frame boxes -> {boxes_path}")


if __name__ == "__main__":
    main()
