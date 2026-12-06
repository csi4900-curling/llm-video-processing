#!/usr/bin/env python3
"""Condensed throw clips — anchor-aligned 10-frame clips, no house gate.

Same clip recipe as throw_windows.py (the anchor is the 10th frame of a
new 10-frame clip, hardlinked from the source clips), but the strict
anchor test never checks for the house: any top-view stone on white ice
may anchor. Without the house gate one physical throw can produce
several candidate anchors (a stopped stone lingering in view, camera-cut
artifact frames, detection dropouts), so the dedup rules are reworked:

  moving gate   1 fps runs (validated on all three matches): two tiers —
                a strict frame is an anchor CANDIDATE if its box moved
                >= MOTION_EPS_PX vs any adjacent global frame (or no
                adjacent box exists to prove it static); SOLID only if
                it moved vs ALL adjacent frames. A camera-cut frame jumps
                hugely on one side but sits still vs its same-shot
                neighbour, so it can never be solid; a stopped stone
                moves nowhere at all
                dense runs (>1 fps extraction, e.g. 40-frame clips):
                CONSISTENT motion — candidate only when EVERY adjacent
                sub-delta is >= DENSE_MOTION_EPS_PX (kills single-delta
                jitter on a stopped stone), and any jump above CUT_CAP_PX
                is treated as a camera cut, not stone motion (a real
                glide never exceeds ~26 px per 0.25 s in this data; cuts
                jump 100-1400 px). Frames whose neighbours are ALL
                cut-scale (one-frame shots) get no motion at all, and so
                do frames sitting on an instability burst — two
                consecutive cut-scale jumps immediately before them mean
                the YOLO box is still hopping between detections after a
                dropout/cut, so the anchor lands on the first STABLE
                frame instead (a burst frame can show the stone still on
                the stick)
  pass 1        continuation: skip when the candidate is within the first
                2 s of its clip and the previous clip has SOLID strict
                frames (a stopped stone or a cut artifact does not count
                as a continuation)
  pass 2        near-contiguous (T=3 s): on a collision keep the EARLIER
                anchor (the first top view of the passage). 1 fps runs:
                replace it only when it is an isolated glitch — solid run
                <= 2 s and forward passage <= 3 s (e.g. a camera-cut
                artifact that must lose to the real stone behind it).
                Dense runs: NEVER replace — the consistent-motion gate +
                cut cap already reject true cut artifacts at candidate
                stage, and replacing pushes anchors into late passage
                ("stone arriving at the house" instead of the release /
                first top view)
  pass 3        removed (its ">= 2 strict frames = duplicate" premise
                breaks without the house gate)

Frame density is auto-detected from frame_boxes.json: full clips with
10*N frames mean N fps. Output clips are ALWAYS 10 frames at 1 s
spacing ending exactly at the anchor instant, so the LLM input format
is unchanged across densities.

Output: <run_dir>/condensed/c_001..c_NNN/ (10 hardlinked frames each)
plus manifest.json (config carries "fps"; source_frames are absolute
dense indices A = clip*40 + d at 4 fps, i.e. time (A-1)/fps seconds).
Existing c_* dirs and manifest.json in the output dir are removed
first, so reruns rebuild deterministically. This does not touch clips/
or throw_windows/.

Examples:
  python stone_motion.py runs/<run_dir> --save-boxes   # GPU, once
  python condensed.py runs/<run_dir>
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
from pathlib import Path

import cv2

from stone_filter import read_labels
from throw_windows import anchor_box_index, clip_num


# Adjacent-frame displacement (px) below which a strict frame is a
# stopped stone in view, not the first top view of a thrown stone.
MOTION_EPS_PX = 0.5  # 1 fps runs: px per 1 s sample

# Dense runs: px per sub-sample (e.g. 0.25 s at 4 fps). A frame is an
# anchor candidate only when EVERY adjacent sub-delta reaches this —
# consistent motion, not a single jitter spike.
DENSE_MOTION_EPS_PX = 0.5

# Dense runs: a neighbour jump above this (px per sub-sample) is a
# camera cut, not stone motion — it is excluded from the gate entirely.
CUT_CAP_PX = 80.0

# Dedup windows in SECONDS (scaled by fps internally).
DEDUP_GAP_TOLERANCE = 3
PASSAGE_WINDOW = 9
ARTIFACT_MAX_RUN = 2
ARTIFACT_MAX_PASAGE = 3
CONTINUATION_SECONDS = 2


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI flags for condensed.py."""
    parser = argparse.ArgumentParser(
        description="Condensed throw clips (no house gate).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(__doc__ or "").split("Examples:", 1)[-1],
    )
    parser.add_argument(
        "run_dir", help="preprocessing run dir (frames + frame_boxes.json)"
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
        "--anchor-white-min",
        type=float,
        default=0.88,
        help=(
            "anchor: minimum white-ice fraction in the box annulus "
            "(default 0.88 — swept on all three matches: recovers "
            "every labeled CHN throw with no SWE/MIL parity change)"
        ),
    )
    parser.add_argument(
        "--anchor-max-stones",
        type=int,
        default=0,
        help=(
            "anchor: max YOLO boxes in an anchor frame (0 = unlimited; "
            "default 0 — the Milano detector outputs many detections "
            "per frame and a cap rejects most real anchors there)"
        ),
    )
    parser.add_argument(
        "--expand",
        type=float,
        default=1.6,
        help="annulus outer size as a multiple of the box half-extent",
    )
    parser.add_argument(
        "--min-side-px",
        type=int,
        default=50,
        help="stone-like: min box side in px (default 50)",
    )
    parser.add_argument(
        "--max-aspect",
        type=float,
        default=1.8,
        help="stone-like: max box aspect ratio (default 1.8)",
    )
    parser.add_argument(
        "--min-grain-frac",
        type=float,
        default=0.30,
        help="stone-like: min granite-gray fraction (default 0.30)",
    )
    parser.add_argument(
        "--min-handle-px",
        type=int,
        default=400,
        help="stone-like: min red-or-yellow handle px (default 400)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        metavar="DIR",
        help="clip output dir (default <run_dir>/condensed)",
    )
    return parser.parse_args(argv)


def box_centers(
    boxes: dict[str, list], fps: int
) -> dict[int, tuple[float, float]]:
    """Absolute frame index -> center of the first stone box.

    A = clip_num * 40 + d at 4 fps (40 frames per full clip); time in
    seconds is (A - 1) / fps. At 1 fps this is the old g = clip*10 + f.
    """
    centers: dict[int, tuple[float, float]] = {}
    for key, frames in boxes.items():
        base = clip_num(key) * 10 * fps
        for f, blist in enumerate(frames, 1):
            if blist:
                b = blist[0]
                centers[base + f] = ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)
    return centers


def motion_flags(
    centers: dict[int, tuple[float, float]], stricts: set[int], fps: int
) -> tuple[set[int], set[int]]:
    """moving/solid sets over the strict frames, per the run's density.

    1 fps: the validated two-tier gate (max/min vs MOTION_EPS_PX).
    Dense: consistent motion — every adjacent sub-delta must reach
    DENSE_MOTION_EPS_PX; jumps above CUT_CAP_PX are cuts and excluded;
    a frame whose neighbours are all cut-scale (one-frame shot) gets no
    motion status at all, and so does a frame on an instability burst
    (two consecutive cut-scale jumps immediately before it — the box is
    still hopping between detections). Frames with no adjacent box keep
    the old dropout behaviour (moving AND solid).
    """
    moving: set[int] = set()
    solid: set[int] = set()
    for a in stricts:
        cx, cy = centers[a]
        nbox = 0
        ds: list[float] = []
        d_prev: float | None = None
        d_prevprev: float | None = None
        if a - 2 in centers and a - 1 in centers:
            px2, py2 = centers[a - 2]
            px1, py1 = centers[a - 1]
            d_prevprev = math.hypot(px1 - px2, py1 - py2)
        for h in (a - 1, a + 1):
            if h not in centers:
                continue
            nbox += 1
            px, py = centers[h]
            d = math.hypot(cx - px, cy - py)
            if h == a - 1:
                d_prev = d
            if fps > 1 and d > CUT_CAP_PX:
                continue
            ds.append(d)
        if nbox == 0:
            moving.add(a)
            solid.add(a)
            continue
        if fps == 1:
            if max(ds) >= MOTION_EPS_PX:
                moving.add(a)
            if min(ds) >= MOTION_EPS_PX:
                solid.add(a)
        elif (
            d_prev is not None
            and d_prev > CUT_CAP_PX
            and d_prevprev is not None
            and d_prevprev > CUT_CAP_PX
        ):
            # Instability burst: the box was still hopping between
            # detections at a-1 and a — not a reliable first top view.
            continue
        elif ds:
            if all(x >= DENSE_MOTION_EPS_PX for x in ds):
                moving.add(a)
            if min(ds) >= DENSE_MOTION_EPS_PX:
                solid.add(a)
    return moving, solid


def passage_len(a: int, solid: set[int], window: int) -> int:
    """Solid strict frames in [a, a + window]."""
    return sum(1 for h in solid if a <= h <= a + window)


def solid_run(a: int, solid: set[int]) -> int:
    """Length of the contiguous run of solid frames containing a."""
    lo = hi = a
    while lo - 1 in solid:
        lo -= 1
    while hi + 1 in solid:
        hi += 1
    return hi - lo + 1


def main() -> None:
    """Run the condensed clip pipeline on one preprocessing run dir."""
    args = parse_args()
    run_dir = Path(args.run_dir).resolve()
    boxes_path = args.boxes or run_dir / "frame_boxes.json"
    if not boxes_path.is_file():
        hint = "run stone_motion.py --save-boxes first"
        msg = f"error: {boxes_path} not found — {hint}"
        raise SystemExit(msg)
    boxes = json.loads(boxes_path.read_text(encoding="utf-8"))
    order = sorted(boxes, key=clip_num)
    by_num = {clip_num(k): k for k in order}

    n_full = max(len(v) for v in boxes.values())
    if n_full % 10:
        msg = (
            f"error: full clips have {n_full} frames — expected a "
            "multiple of 10 (10 per second of extraction)"
        )
        raise SystemExit(msg)
    fps = n_full // 10

    print(
        f"{len(order)} clips | {sum(len(v) for v in boxes.values())} "
        f"frames @ {fps} fps | anchor: white>={args.anchor_white_min} "
        f"stones<={args.anchor_max_stones or 'any'}"
    )

    centers = box_centers(boxes, fps)

    # --- strict test per frame (image pass) ---------------------------
    strict: dict[str, list[tuple[int, int]]] = {}
    strict_set: set[int] = set()
    for key in order:
        base = clip_num(key) * 10 * fps
        st: list[tuple[int, int]] = []
        for f, blist in enumerate(boxes[key], 1):
            if not blist:
                continue
            img = cv2.imread(str(run_dir / key / f"frame_{f:04d}.jpg"))
            if img is None:
                print(f"warning: cannot read {key}/frame_{f:04d}.jpg")
                continue
            if anchor_box_index(img, blist, args) < 0:
                continue
            a = base + f
            st.append((f, a))
            strict_set.add(a)
        strict[key] = st

    moving, solid = motion_flags(centers, strict_set, fps)

    for i, key in enumerate(order, 1):
        st = strict[key]
        mark = "qual=-"
        if st:
            fs = [f for f, _ in st]
            mv = [f for f, a in st if a in moving]
            so = [f for f, a in st if a in solid]
            mark = (
                f"strict=[{','.join(map(str, fs))}]"
                + (f" moving=[{','.join(map(str, mv))}]" if mv else "")
                + (f" solid=[{','.join(map(str, so))}]" if so else "")
            )
        print(f"[{i}/{len(order)}] {key} -> {mark}")

    # --- candidate per clip: first MOVING strict frame ----------------
    cand: dict[int, tuple[int, int]] = {}
    for key in order:
        for f, a in strict[key]:
            if a in moving:
                cand[clip_num(key)] = (f, a)
                break

    # --- pass 1: continuation (candidate early after a solid clip) ----
    # The previous clip must have SOLID strict frames to count as a
    # continuation: a stopped stone or a camera-cut artifact is not
    # solid, so it does not extend into this clip.
    prev_solid = {
        cn: any(
            x in solid
            for x in range(cn * 10 * fps + 1, cn * 10 * fps + 10 * fps + 1)
        )
        for cn in {clip_num(k) for k in order}
    }
    surv: list[int] = []
    for cn, (f, a) in cand.items():
        if f <= CONTINUATION_SECONDS * fps and prev_solid.get(cn - 1):
            continue
        surv.append(a)

    # --- pass 2: near-contiguous dedup --------------------------------
    # Keep the earlier anchor (the first top view of the passage).
    # 1 fps runs: replace it only when it is an isolated glitch — short
    # solid run AND short forward passage, e.g. a camera-cut artifact
    # that must lose to the real stone behind it. Dense runs never
    # replace: the consistent-motion gate + cut cap already reject true
    # cut artifacts at candidate stage, and replacing pushes anchors
    # into late passage (house arrival instead of release / first top
    # view).
    final: list[int] = []
    prev_a: int | None = None
    for a in sorted(surv):
        if (
            prev_a is not None
            and a - PASSAGE_WINDOW * fps <= prev_a + DEDUP_GAP_TOLERANCE * fps
        ):
            if fps == 1 and (
                solid_run(prev_a, solid) <= ARTIFACT_MAX_RUN * fps
                and passage_len(prev_a, solid, PASSAGE_WINDOW * fps)
                <= ARTIFACT_MAX_PASAGE * fps
            ):
                final[-1] = a
            continue
        final.append(a)
        prev_a = a

    # --- build clip dirs + manifest -----------------------------------
    final.sort()
    out_dir = args.output_dir or run_dir / "condensed"
    if out_dir.exists():
        for d in sorted(out_dir.glob("c_*")):
            shutil.rmtree(d)
        old_man = out_dir / "manifest.json"
        if old_man.is_file():
            old_man.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)

    labels = read_labels(run_dir)
    windows: list[dict[str, object]] = []
    covered_all: set[str] = set()
    for i, a in enumerate(final, 1):
        key = by_num[(a - 1) // (10 * fps)]
        f = (a - 1) % (10 * fps) + 1
        # 1 s-spaced frames ending exactly at the anchor instant:
        # a-9s, a-8s, ..., a-s, a (s = fps sub-samples per second).
        src = [h for h in (a - fps * (9 - k) for k in range(10)) if h >= 1]
        wdir = out_dir / f"c_{i:03d}"
        wdir.mkdir(parents=True)
        for j, h in enumerate(src, 1):
            ck = by_num.get((h - 1) // (10 * fps))
            if ck is None:
                print(f"warning: no clip for absolute frame {h}")
                continue
            cf = (h - 1) % (10 * fps) + 1
            src_file = run_dir / ck / f"frame_{cf:04d}.jpg"
            dst_file = wdir / f"frame_{j:04d}.jpg"
            if not src_file.is_file():
                print(f"warning: missing source frame {src_file}")
                continue
            os.link(src_file, dst_file)
        covered = []
        for c in sorted(labels, key=clip_num):
            if not labels[c]:
                continue
            clo = clip_num(c) * 10 * fps + 1
            chi = clo + 10 * fps - 1
            if max(a - PASSAGE_WINDOW * fps, clo) <= min(a, chi):
                covered.append(c)
        covered_all.update(covered)
        windows.append(
            {
                "clip": f"c_{i:03d}",
                "from_clip": key,
                "first_top_view_frame": f,
                "anchor_global_frame": a,
                "source_frames": src,
                "labeled_clips_covered": covered,
            }
        )

    manifest = {
        "config": {
            "fps": fps,
            "anchor_white_min": args.anchor_white_min,
            "anchor_max_stones": args.anchor_max_stones,
            "expand": args.expand,
            "min_side_px": args.min_side_px,
            "max_aspect": args.max_aspect,
            "min_grain_frac": args.min_grain_frac,
            "min_handle_px": args.min_handle_px,
            "motion_eps_px": MOTION_EPS_PX,
            "dense_motion_eps_px": DENSE_MOTION_EPS_PX,
            "cut_cap_px": CUT_CAP_PX,
            "dedup_gap_tolerance": DEDUP_GAP_TOLERANCE,
            "artifact_max_run": ARTIFACT_MAX_RUN,
            "artifact_max_passage": ARTIFACT_MAX_PASAGE,
        },
        "n_clips": len(windows),
        "windows": windows,
    }
    if labels:
        trues = [c for c in labels if labels[c]]
        n_cov = len(covered_all & set(trues))
        manifest["labels_covered"] = f"{n_cov}/{len(trues)}"
        manifest["labels_uncovered"] = sorted(
            set(trues) - covered_all, key=clip_num
        )
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    print(f"\n{len(windows)} condensed clips -> {out_dir}")
    if labels:
        trues = [c for c in labels if labels[c]]
        miss = sorted(set(trues) - covered_all, key=clip_num)
        n_cov = len(covered_all & set(trues))
        tail = f" | uncovered: {', '.join(miss)}" if miss else ""
        print(f"labels covered: {n_cov}/{len(trues)}{tail}")


if __name__ == "__main__":
    main()
