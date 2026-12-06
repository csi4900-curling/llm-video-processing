#!/usr/bin/env python3
"""Shot-aligned candidate windows from saved YOLO boxes (TODO.md P0, A3).

Runs fully OFFLINE on <run_dir>/frame_boxes.json (written by
`stone_motion.py --save-boxes`) — no model, no GPU.

Why: per-clip keep/skip rules are limited by the fixed 10 s windows — a
glide straddling a clip edge can be invisible to every single clip's own
metrics. Here we track stones continuously across the whole match (clips
are temporally contiguous, so cross-clip frame pairs are just normal
consecutive frames) and emit candidate WINDOWS around motion episodes:

  window = [first motion - lead_s, last motion + trail_s]

A throw's release happens at/before the first visible stone motion, so a
generous lead-in (~8 s on this footage) should contain it. Windows
replace the fixed clips as LLM input: fewer, and each is aligned to an
actual shot (also addresses P1 boundary cuts).

Second signal (--lone): the "top-down lone stone on open ice" signature —
a frame where some stone box has no other stone box within --iso-dist px.
Racked/house stones cluster; a gliding stone sits alone. Runs of >=
--lone-min consecutive such frames seed windows too. This is a static
signature: it catches slow creeps under the motion threshold.

Evaluation vs labels.json: RECALL = labeled throw clips overlapped by at
least one window (must be 100% before this replaces fixed clips). Window
count / seconds covered is the precision-side proxy; the LLM still judges
each window (cleanup/stowing also move stones).

Examples:
  python shot_windows.py runs/<run_dir> --exclude clip_001
  python shot_windows.py runs/<run_dir> --exclude clip_001 --lone
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path


# experiments sit outside src/; make the pipeline modules importable.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stone_filter import read_labels
from stone_motion import match_motion


OUTPUT_FILENAME = "shot_windows.json"


def clip_num(key: str) -> int:
    """Numeric part of a clip key ('clip_042' -> 42)."""
    return int(key.rsplit("_", 1)[1])


def load_timeline(
    boxes: dict[str, list], clip_len: float, fps: float
) -> list[tuple[float, list[tuple[float, float]]]]:
    """Flatten per-clip xyxy boxes into a global (t_sec, centroids) list."""
    frames: list[tuple[float, list[tuple[float, float]]]] = []
    for key in sorted(boxes, key=clip_num):
        t0 = (clip_num(key) - 1) * clip_len
        for i, xyxy in enumerate(boxes[key]):
            cents = [((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0) for b in xyxy]
            frames.append((t0 + i / fps, cents))
    return frames


def pair_residuals(
    frames: list[tuple[float, list[tuple[float, float]]]],
    max_link: float,
    fps: float,
) -> list[float | None]:
    """Most-displaced-stone residual per consecutive frame pair.

    None where the pair is not temporally contiguous (an excluded or
    missing clip breaks the timeline; such pairs must never be matched).
    """
    out: list[float | None] = []
    for i in range(1, len(frames)):
        dt = frames[i][0] - frames[i - 1][0]
        if dt > 1.5 / fps:
            out.append(None)
            continue
        _, _, resid = match_motion(frames[i - 1][1], frames[i][1], max_link)
        out.append(resid)
    return out


def find_episodes(
    resids: list[float | None], min_px: float, max_gap: int
) -> list[tuple[int, int]]:
    """Maximal (first_pair, last_pair) runs of active pairs.

    A pair is active when its residual >= min_px. Inactive gaps of <=
    max_gap pairs are bridged — detection dropouts fragment real glides,
    and the offline sweep showed isolated single pairs carry throw signal.
    """
    episodes: list[tuple[int, int]] = []
    start: int | None = None
    last: int | None = None
    for p, r in enumerate(resids):
        if r is None or r < min_px:
            continue
        if start is None:
            start = p
        elif last is not None and p - last > max_gap + 1:
            episodes.append((start, last))
            start = p
        last = p
    if start is not None and last is not None:
        episodes.append((start, last))
    return episodes


def lone_flags(
    frames: list[tuple[float, list[tuple[float, float]]]], iso_dist: float
) -> list[bool]:
    """True for frames where some stone has no other stone nearby.

    A gliding stone sits alone on open ice; racked stones and house
    stones cluster within a few tens of px of each other.
    """
    out: list[bool] = []
    for _, cents in frames:
        lone = False
        for i, (x, y) in enumerate(cents):
            if all(
                math.hypot(x - ox, y - oy) > iso_dist
                for j, (ox, oy) in enumerate(cents)
                if j != i
            ):
                lone = True
                break
        out.append(lone)
    return out


def lone_runs(flags: list[bool], min_len: int) -> list[tuple[int, int]]:
    """Maximal (first_frame, last_frame) runs of lone frames >= min_len."""
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for i, flag in enumerate([*flags, False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            if i - start >= min_len:
                runs.append((start, i - 1))
            start = None
    return runs


def build_windows(
    frames: list[tuple[float, list[tuple[float, float]]]],
    resids: list[float | None],
    args: argparse.Namespace,
) -> tuple[list[tuple[float, float, list[str]]], int]:
    """Merge motion-episode and lone-run windows; return (merged, n_ep)."""
    episodes = find_episodes(resids, args.min_px, args.max_gap)
    raw: list[tuple[float, float, str]] = []
    for p0, p1 in episodes:
        raw.append(
            (
                frames[p0][0] - args.lead,
                frames[p1 + 1][0] + args.trail,
                "motion",
            )
        )
    if args.lone:
        runs = lone_runs(lone_flags(frames, args.iso_dist), args.lone_min)
        for f0, f1 in runs:
            raw.append(
                (frames[f0][0] - args.lead, frames[f1][0] + args.trail, "lone")
            )
    raw.sort()
    merged: list[tuple[float, float, list[str]]] = []
    for s, e, src in raw:
        if merged and s <= merged[-1][1] + args.merge_gap:
            ms, me, msrc = merged[-1]
            if src not in msrc:
                msrc.append(src)
            merged[-1] = (ms, max(me, e), msrc)
        else:
            merged.append((s, e, [src]))
    return merged, len(episodes)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the shot-windows experiment."""
    parser = argparse.ArgumentParser(
        description=(
            "Shot-aligned candidate windows from saved YOLO boxes (A3)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(__doc__ or "").split("Examples:", 1)[-1],
    )
    parser.add_argument(
        "run_dir", help="preprocessing run dir containing frame_boxes.json"
    )
    parser.add_argument(
        "--boxes",
        type=Path,
        default=None,
        metavar="FILE",
        help=(
            "frame_boxes.json path (default <run_dir>/frame_boxes.json; "
            "written by stone_motion.py --save-boxes)"
        ),
    )
    parser.add_argument(
        "--clip-len",
        type=float,
        default=10.0,
        help="seconds per fixed clip (default 10)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=1.0,
        help="frame rate the boxes were saved at (default 1)",
    )
    parser.add_argument(
        "--min-px",
        type=float,
        default=8.0,
        help="centroid displacement counting as motion per pair (default 8)",
    )
    parser.add_argument(
        "--max-link",
        type=float,
        default=150.0,
        help="maximum centroid jump matched as the same stone (default 150)",
    )
    parser.add_argument(
        "--max-gap",
        type=int,
        default=2,
        help=(
            "inactive frame pairs bridged inside one episode — detection "
            "dropouts fragment glides (default 2)"
        ),
    )
    parser.add_argument(
        "--lead",
        type=float,
        default=8.0,
        help=(
            "seconds of lead-in before the first motion — must cover the "
            "release that precedes trackable stone motion (default 8; on "
            "the China-Canada match the fast push-out at 1 fps sampling "
            "and broadcast cutaways delay visible stone motion by up to "
            "~8 s after the release)"
        ),
    )
    parser.add_argument(
        "--trail",
        type=float,
        default=2.0,
        help="seconds kept after the last motion (default 2)",
    )
    parser.add_argument(
        "--lone",
        action="store_true",
        help=(
            "also seed windows from runs of lone-stone-on-open-ice frames "
            "(static signature; catches slow creeps under --min-px)"
        ),
    )
    parser.add_argument(
        "--iso-dist",
        type=float,
        default=150.0,
        help=(
            "a stone counts as 'lone' when no other stone box is within "
            "this many px (default 150)"
        ),
    )
    parser.add_argument(
        "--lone-min",
        type=int,
        default=3,
        help="minimum consecutive lone frames to seed a window (default 3)",
    )
    parser.add_argument(
        "--merge-gap",
        type=float,
        default=1.0,
        help=("windows closer than this many seconds are merged (default 1)"),
    )
    parser.add_argument(
        "--exclude",
        default=None,
        help=(
            "comma-separated clip keys to ignore in the label comparison "
            "(e.g. clip_001 intro animation)"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        metavar="FILE",
        help=f"results JSON path (default <run_dir>/{OUTPUT_FILENAME})",
    )
    return parser.parse_args()


def main() -> None:
    """Build shot-aligned windows offline and evaluate them vs labels."""
    args = parse_args()
    run_dir = Path(args.run_dir).expanduser()
    boxes_path = args.boxes or run_dir / "frame_boxes.json"
    if not boxes_path.is_file():
        sys.exit(
            f"error: {boxes_path} not found — "
            "run stone_motion.py --save-boxes first"
        )
    boxes = json.loads(boxes_path.read_text(encoding="utf-8"))
    labels = read_labels(run_dir)
    excluded: set[str] = set()
    if args.exclude:
        excluded = {c.strip() for c in args.exclude.split(",") if c.strip()}
        labels = {k: v for k, v in labels.items() if k not in excluded}

    frames = load_timeline(boxes, args.clip_len, args.fps)
    resids = pair_residuals(frames, args.max_link, args.fps)
    merged, n_episodes = build_windows(frames, resids, args)

    order = sorted(boxes, key=clip_num)
    n = len(order)
    total_s = clip_num(order[-1]) * args.clip_len
    covered_clips = 0
    uncovered_labeled: list[str] = []
    for k in order:
        c_start = (clip_num(k) - 1) * args.clip_len
        c_end = clip_num(k) * args.clip_len
        if any(s < c_end and e > c_start for s, e, _ in merged):
            covered_clips += 1
        elif labels.get(k):
            uncovered_labeled.append(k)
    labeled_total = sum(1 for k in order if labels.get(k))
    n_covered_labels = labeled_total - len(uncovered_labeled)
    recall = 100 * n_covered_labels / labeled_total if labeled_total else 0.0
    covered_s = sum(e - s for s, e, _ in merged)

    print(
        f"{n} clips, {len(frames)} frames | "
        f"episodes={n_episodes} windows={len(merged)} "
        f"({covered_s:.0f}s of {total_s:.0f}s covered)"
    )
    print(
        f"labeled throws covered: {n_covered_labels}/{labeled_total} "
        f"({recall:.1f}%)"
    )
    if uncovered_labeled:
        print(f"  UNCOVERED: {', '.join(uncovered_labeled)}")
    print(
        f"clips overlapped by >=1 window: {covered_clips}/{n} "
        f"({100 * covered_clips / n:.1f}%) — equivalent skip rate "
        f"{100 * (1 - covered_clips / n):.1f}% vs 836 fixed clips"
    )
    if merged:
        lens = [e - s for s, e, _ in merged]
        print(
            f"window length: mean {sum(lens) / len(lens):.1f}s, "
            f"max {max(lens):.0f}s"
        )

    out_path = args.output or run_dir / OUTPUT_FILENAME
    doc = {
        "run": {
            "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "boxes_file": str(boxes_path),
            "clip_len": args.clip_len,
            "fps": args.fps,
            "min_px": args.min_px,
            "max_link": args.max_link,
            "max_gap": args.max_gap,
            "lead_s": args.lead,
            "trail_s": args.trail,
            "lone": args.lone,
            "iso_dist": args.iso_dist,
            "lone_min": args.lone_min,
            "merge_gap": args.merge_gap,
            "excluded": sorted(excluded),
        },
        "stats": {
            "n_clips": n,
            "n_frames": len(frames),
            "n_episodes": n_episodes,
            "n_windows": len(merged),
            "covered_s": round(covered_s, 1),
            "total_s": total_s,
            "clips_covered": covered_clips,
            "equivalent_skip_rate_pct": round(
                100 * (1 - covered_clips / n), 1
            ),
            "labeled_total": labeled_total,
            "labeled_covered": n_covered_labels,
            "recall_pct": round(recall, 1),
        },
        "uncovered_labeled": uncovered_labeled,
        # [start_s, end_s, sources] — seconds from match start
        "windows": [
            [round(s, 1), round(e, 1), "+".join(srcs)] for s, e, srcs in merged
        ],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"results -> {out_path}")


if __name__ == "__main__":
    main()
