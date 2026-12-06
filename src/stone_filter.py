#!/usr/bin/env python3
"""Standalone no-stone prefilter experiment (TODO.md P0, candidate A).

Runs a local YOLO curling-stone detector over the EXTRACTED FRAMES of a
preprocessing run dir and reports which clips show at least one stone.
A clip with no visible stone cannot contain a throw, so such clips could be
skipped in LLM classification. Experiment script only — not wired into the
GUI or the CLI pipeline yet.

ultralytics is not a project dependency yet; install it with:
    uv pip install ultralytics

Examples:
  python stone_filter.py runs/<run_dir> --limit 5   # quick smoke test
  python stone_filter.py runs/<run_dir>             # all clips
  python stone_filter.py runs/<run_dir> --clips clip_001,clip_032
  python stone_filter.py runs/<run_dir> --labeled-throws --nonthrow-sample 100
  python stone_filter.py runs/<run_dir> --device cuda   # much faster

Output: <run_dir>/stone_filter.json plus a summary on stdout. If the run dir
has labels.json, the summary also reports false skips (labeled throws flagged
as no-stone) — that must be 0 before the filter can be trusted.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import vp_common as vpc


# ultralytics ships no usable type info; match cosmos.py's pragmas
# pyright: reportExplicitAny=false
# pyright: reportAny=false
# pyright: reportUnknownVariableType=false
# pyright: reportUnknownMemberType=false
# pyright: reportUnknownArgumentType=false

DEFAULT_WEIGHTS = (
    Path(__file__).resolve().parent
    / "yolo"
    / "Stone Detector"
    / "weights"
    / "stones_v4.pt"
)
OUTPUT_FILENAME = "stone_filter.json"


def pin_cuda_gpu() -> None:
    """Pin CUDA to the .env GPU before torch loads (same as app/main.py).

    The inference server fills GPU 0; without this, 'auto' device selection
    would target the busy GPU. A shell export always wins.
    """
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        return
    env = vpc.load_env_file(vpc.ENV_FILE)
    value = env.get("CUDA_VISIBLE_DEVICES", "").strip()
    if value:
        os.environ["CUDA_VISIBLE_DEVICES"] = value


def read_labels(run_dir: Path) -> dict[str, bool]:
    """The user's throw labels from labels.json ({} if absent)."""
    try:
        data = json.loads(
            (run_dir / "labels.json").read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError):
        return {}
    return {k: bool(v) for k, v in data.items() if isinstance(k, str)}


def clip_key(clip: Path) -> str:
    """Stable key for a clip within its run dir: the clip folder name.

    Same semantics as app/batch.clip_key, which cannot be imported here
    without pulling PySide6 into this standalone script.
    """
    return Path(clip).parent.name


def select_clips(
    clips: list[Path], args: argparse.Namespace, labels: dict[str, bool]
) -> list[Path]:
    """Apply the --clips / --labeled-throws / --nonthrow-sample selection."""
    if args.clips:
        wanted = {c.strip() for c in args.clips.split(",") if c.strip()}
        sel = [c for c in clips if Path(c).parent.name in wanted]
        missing = wanted - {Path(c).parent.name for c in sel}
        if missing:
            sys.exit(f"error: no such clip(s): {', '.join(sorted(missing))}")
    else:
        throw_keys = {k for k, v in labels.items() if v}
        parts: list[Path] = []
        if args.labeled_throws:
            parts += [c for c in clips if Path(c).parent.name in throw_keys]
        if args.nonthrow_sample:
            pool = [c for c in clips if Path(c).parent.name not in throw_keys]
            # Fixed seed -> reproducible sample (not crypto, hence the noqa).
            rng = random.Random(0)  # noqa: S311
            parts += rng.sample(pool, min(args.nonthrow_sample, len(pool)))
        sel = parts or list(clips)
    return sel[: args.limit] if args.limit else sel


def pick_frames(frames: list[Path], max_frames: int | None) -> list[Path]:
    """Evenly subsample a frame list to at most max_frames entries."""
    if max_frames is None or len(frames) <= max_frames:
        return frames
    step = len(frames) / max_frames
    return [frames[int(i * step)] for i in range(max_frames)]


def report_label_overlap(
    labels: dict[str, bool], has_stone: dict[str, bool | None]
) -> None:
    """Print false-skip stats for labeled throws covered by the results.

    A false skip (labeled throw flagged as no-stone) is the failure mode
    that would make the prefilter unsafe; it must be zero before use.
    """
    labeled_throws = sorted(k for k, v in labels.items() if v)
    tested = [k for k in labeled_throws if k in has_stone]
    false_skips = [k for k in tested if has_stone[k] is not True]
    if not labeled_throws:
        return
    print(
        f"labels.json: {len(labeled_throws)} labeled throws, "
        f"{len(tested)} in this test set"
    )
    if false_skips:
        print(f"FALSE SKIPS ({len(false_skips)}):")
        for k in false_skips:
            print(f"  {k}")
    elif tested:
        print("false skips: 0 (no labeled throw flagged as no-stone)")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the stone filter experiment."""
    parser = argparse.ArgumentParser(
        description=(
            "YOLO no-stone prefilter experiment (TODO.md P0, candidate A)."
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
        "--max-frames",
        type=int,
        default=None,
        metavar="N",
        help="evenly subsample to at most N frames per clip (default: all)",
    )
    parser.add_argument(
        "--clips",
        default=None,
        help="comma-separated clip keys to test (overrides other selection)",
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
        "--dry-run",
        action="store_true",
        help="list clips/frames and resolved settings; do not load the model",
    )
    return parser.parse_args()


def main() -> None:
    """Run the YOLO stone filter over a run dir's extracted frames."""
    args = parse_args()
    pin_cuda_gpu()

    run_dir = Path(args.run_dir).expanduser()
    if not run_dir.is_dir():
        sys.exit(f"error: not a directory: {run_dir}")
    clips = vpc.find_videos(run_dir)
    if not clips:
        sys.exit(f"error: no video files under {run_dir}")

    labels = read_labels(run_dir)
    clips = select_clips(clips, args, labels)
    per_clip_frames: dict[str, list[Path]] = {}
    for c in clips:
        per_clip_frames[clip_key(c)] = pick_frames(
            vpc.find_frames(c.parent), args.max_frames
        )
    n_frames = sum(len(f) for f in per_clip_frames.values())
    print(
        f"{len(clips)} clips, {n_frames} frames | "
        f"device={args.device} min_conf={args.min_conf:g}"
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
    print(f"classes: {model.names}")

    results: dict[str, dict] = {}
    for i, c in enumerate(clips, 1):
        key = clip_key(c)
        frames = per_clip_frames[key]
        rec: dict = {
            "has_stone": None,
            "n_frames": len(frames),
            "n_detections": 0,
            "max_conf": None,
            "best_frame": None,
        }
        if not frames:
            results[key] = rec
            print(f"[{i}/{len(clips)}] {key} -> ? (no extracted frames)")
            continue
        preds = model.predict(
            frames, conf=args.min_conf, device=device, verbose=False
        )
        for f, pred in zip(frames, preds, strict=True):
            # ultralytics' partial type info types predict() results as
            # Tensors; the runtime object is a Results with .boxes.
            boxes = pred.boxes  # pyright: ignore[reportAttributeAccessIssue]
            if boxes is None or len(boxes) == 0:
                continue
            confs = [float(x) for x in boxes.conf.tolist()]
            best = max(confs)
            rec["n_detections"] += len(confs)
            if rec["max_conf"] is None or best > rec["max_conf"]:
                rec["max_conf"] = round(best, 4)
                rec["best_frame"] = f.name
        rec["has_stone"] = rec["n_detections"] > 0
        results[key] = rec
        mark = "STONE" if rec["has_stone"] else "no stone"
        conf = (
            f" (max {rec['max_conf']:.2f})"
            if rec["max_conf"] is not None
            else ""
        )
        print(f"[{i}/{len(clips)}] {key} -> {mark}{conf}")

    elapsed = round(time.monotonic() - t0, 1)
    n_stone = sum(1 for r in results.values() if r["has_stone"] is True)
    n_none = sum(1 for r in results.values() if r["has_stone"] is False)
    n_unknown = len(results) - n_stone - n_none
    skip_rate = n_none / len(results) if results else 0.0
    print()
    extra = f"   unknown: {n_unknown}" if n_unknown else ""
    print(f"with stone: {n_stone}   no stone: {n_none}{extra}")
    print(f"skip rate (no-stone clips): {100 * skip_rate:.1f}%")
    print(
        f"elapsed: {elapsed}s ({len(results) / max(elapsed, 0.1):.2f} clips/s)"
    )
    report_label_overlap(
        labels, {k: r["has_stone"] for k, r in results.items()}
    )

    out_path = args.output or run_dir / OUTPUT_FILENAME
    doc = {
        "run": {
            "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "weights": str(args.weights),
            "device": device,
            "min_conf": args.min_conf,
            "max_frames": args.max_frames,
            "n_clips": len(results),
            "n_with_stone": n_stone,
            "n_without_stone": n_none,
            "elapsed_s": elapsed,
        },
        "results": dict(sorted(results.items())),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"results -> {out_path}")


if __name__ == "__main__":
    main()
