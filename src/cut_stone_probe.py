#!/usr/bin/env python3
"""Probe: camera cuts whose new shot shows exactly one stone.

Hypothesis (user, 2026-11-14): after every throw the broadcast cuts to a
shot showing the thrown stone, and that cut frame often contains exactly
ONE YOLO stone box. This probe lists every detected camera cut, counts
the stone boxes in the first frame of the new shot (plus the next 4
sub-frames for context), and cross-references the one-stone cuts with
labels.json where available:

  per labeled throw : nearest one-stone cut + offset from label start
  coverage          : throws with a one-stone cut within [start, +50 s]
  orphans           : one-stone cuts not within 50 s after any throw

No clips are built — this is the first step of the cut-based experiment.

Examples:
  python cut_stone_probe.py runs/<run_dir> --video media/<match>.mkv
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from scenedetect import SceneManager, open_video
from scenedetect.detectors import ContentDetector

from stone_filter import read_labels
from throw_windows import clip_num


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI flags for cut_stone_probe.py."""
    parser = argparse.ArgumentParser(
        description="Probe camera cuts for one-stone shots.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(__doc__ or "").split("Examples:", 1)[-1],
    )
    parser.add_argument(
        "run_dir", help="preprocessing run dir (frames + frame_boxes.json)"
    )
    parser.add_argument(
        "--video",
        type=Path,
        required=True,
        metavar="FILE",
        help="full source video (the one the run's clips were cut from)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=27.0,
        help="ContentDetector threshold (default 27.0)",
    )
    parser.add_argument(
        "--min-scene-len",
        type=int,
        default=15,
        help=(
            "minimum scene length in SOURCE-video frames "
            "(default 15 = 0.5 s at 30 fps)"
        ),
    )
    parser.add_argument(
        "--backend",
        choices=("opencv", "pyav"),
        default="opencv",
        help=(
            "video decode backend (default opencv; use pyav for AV1 "
            "webm files that OpenCV cannot decode)"
        ),
    )
    return parser.parse_args(argv)


def load_boxes(run_dir: Path) -> tuple[dict[str, list], int]:
    """frame_boxes.json plus the run's fps (10 frames per second)."""
    boxes_path = run_dir / "frame_boxes.json"
    if not boxes_path.is_file():
        msg = f"error: {boxes_path} not found — run stone_motion.py first"
        raise SystemExit(msg)
    boxes = json.loads(boxes_path.read_text(encoding="utf-8"))
    n_full = max(len(v) for v in boxes.values())
    if n_full % 10:
        msg = (
            f"error: full clips have {n_full} frames — expected a "
            "multiple of 10 (10 per second of extraction)"
        )
        raise SystemExit(msg)
    return boxes, n_full // 10


def detect_cuts(video_path: Path, args: argparse.Namespace) -> list[float]:
    """Scene start times (seconds) after the first scene."""
    video = open_video(str(video_path), backend=args.backend)
    scene_manager = SceneManager()
    scene_manager.add_detector(
        ContentDetector(
            threshold=args.threshold, min_scene_len=args.min_scene_len
        )
    )
    print(f"detecting scenes in {video_path.name} ...")
    scene_manager.detect_scenes(video, show_progress=True)
    scenes = scene_manager.get_scene_list()
    if not scenes:
        msg = "error: no scenes detected — check the video path"
        raise SystemExit(msg)
    return [start.seconds for start, _end in scenes[1:]]


def box_counts(
    by_num: dict[int, str],
    boxes: dict[str, list],
    a: int,
    fps: int,
    n_frames: int,
) -> list[int]:
    """Stone-box counts for absolute frames a .. a+n_frames-1."""
    out: list[int] = []
    for h in range(a, a + n_frames):
        key = by_num.get((h - 1) // (10 * fps))
        if key is None:
            break
        out.append(len(boxes[key][(h - 1) % (10 * fps)]))
    return out


def main(argv: list[str] | None = None) -> None:
    """Detect cuts, count stones per new shot, cross-reference labels."""
    args = parse_args(argv)
    run_dir = Path(args.run_dir).resolve()
    boxes, fps = load_boxes(run_dir)
    by_num = {clip_num(k): k for k in boxes}
    a_max = max(clip_num(k) * 10 * fps + len(v) for k, v in boxes.items())

    cuts = detect_cuts(args.video, args)
    print(
        f"{len(cuts)} cuts (threshold={args.threshold}, "
        f"min_scene_len={args.min_scene_len})"
    )

    rows: list[dict[str, object]] = []
    hist: Counter[int] = Counter()
    for tc in cuts:
        a = round(tc * fps) + 1
        if not 1 <= a <= a_max:
            continue
        counts = box_counts(by_num, boxes, a, fps, 5)
        if not counts:
            continue
        hist[counts[0]] += 1
        rows.append(
            {
                "t": round(tc, 3),
                "frame": a,
                "boxes": counts,
                "one_stone": counts[0] == 1,
            }
        )

    one = [r for r in rows if r["one_stone"]]
    print("\nstone-box count at the cut frame (first frame of new shot):")
    for n in sorted(hist):
        bar = "#" * hist[n]
        print(f"  {n:2d} stone(s): {hist[n]:4d} {bar}")
    print(f"\ncuts with exactly one stone: {len(one)} / {len(rows)}")

    labels = read_labels(run_dir)
    doc: dict[str, object] = {
        "config": {
            "video": str(args.video),
            "fps": fps,
            "threshold": args.threshold,
            "min_scene_len": args.min_scene_len,
        },
        "n_cuts": len(rows),
        "box_count_hist_at_cut": {str(k): v for k, v in sorted(hist.items())},
        "cuts": rows,
    }

    if labels:
        trues = sorted((c for c in labels if labels[c]), key=clip_num)
        starts = {c: clip_num(c) * 10 for c in trues}
        per_throw: list[dict[str, object]] = []
        covered = 0
        for c in trues:
            s = starts[c]
            near = [
                r["t"]
                for r in one
                if isinstance(r["t"], float) and s <= r["t"] <= s + 50
            ]
            if near:
                covered += 1
                per_throw.append(
                    {
                        "label": c,
                        "start": s,
                        "nearest_one_stone_cut": min(near),
                        "offset_s": round(min(near) - s, 2),
                        "n_cuts_in_window": len(near),
                    }
                )
            else:
                per_throw.append(
                    {
                        "label": c,
                        "start": s,
                        "nearest_one_stone_cut": None,
                        "offset_s": None,
                        "n_cuts_in_window": 0,
                    }
                )
        orphans = [
            r["t"]
            for r in one
            if isinstance(r["t"], float)
            and not any(s <= r["t"] <= s + 50 for s in starts.values())
        ]
        doc["labels"] = {
            "labeled_total": len(trues),
            "covered_within_50s": covered,
            "per_throw": per_throw,
            "orphan_one_stone_cuts": orphans,
        }
        print(
            f"\nlabeled throws with a one-stone cut within +50 s: "
            f"{covered}/{len(trues)}"
        )
        miss = [p for p in per_throw if p["nearest_one_stone_cut"] is None]
        if miss:
            print("  uncovered: " + ", ".join(str(p["label"]) for p in miss))
        offsets = sorted(
            p["offset_s"]
            for p in per_throw
            if isinstance(p["offset_s"], float)
        )
        if offsets:
            n = len(offsets)
            print(
                f"  offset from label start (s): "
                f"min={offsets[0]:.1f} median={offsets[n // 2]:.1f} "
                f"max={offsets[-1]:.1f}"
            )
        print(f"orphan one-stone cuts (>50 s after any throw): {len(orphans)}")
        for t in orphans:
            print(f"  {t:.2f}")

    out_path = run_dir / "cut_probe.json"
    out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"\nresults -> {out_path}")


if __name__ == "__main__":
    main()
