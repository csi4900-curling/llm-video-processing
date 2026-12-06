#!/usr/bin/env python3
"""Anchor-aligned throw windows for the LLM pass.

Builds one 10-frame window per detected throw. The window is anchored on
the first frame of a kept clip that shows a stone in strict top view,
and covers the 9 frames before the anchor plus the anchor itself — so
the release motion precedes the top view in every window.

Runs offline on <run_dir>/frame_boxes.json (from stone_motion.py
--save-boxes) + the extracted frames — no GPU.

House detection: the "house target visible" check uses an RGB window
on ring-colored pixels (default = Beijing 2022 blue). If
<run_dir>/ring_colors.json exists (written by ring_probe.py after its
aerial-view probe), its validated config is used instead — either a
match-specific RGB window or structural aerial-house detection for
broadcasts whose boards share the ring's hue; --ring-rgb overrides
both. In structural mode "house visible" also includes frames where
the full house is seen in perspective (wide) view — an ellipse-aware
concentric-structure check that catches squashed end-of-sheet views
the top-down aerial detector misses — and frames where the match's
derived ring window counts more px than the stage threshold in its
center band (anchor_ring_* in the manifest), which catches a
prominent house cut off by the frame edge that the aerial detector's
edge-touch filter cannot see. Use --house-mode structural to force
this without a probe file; trigger-happy YOLO runs (many boxes per
frame) usually need --anchor-max-stones 0.

Pipeline (defaults tuned on the China-Canada match):

1. STAGE 1 — keep gate: a frame qualifies when it has a lone stone box
   (no other box within --iso-dist px), a white-ice annulus around it
   (>= --gate-white-min of min-channel > 170 at --expand), and the
   house target is not visible (house-blue px in the frame center band
   <= --qual-max-px). A clip is KEPT when it or the NEXT clip has >= 1
   qualifying frame.
2. STAGE 2 — anchor: the first frame of a kept clip with house px <=
   --anchor-house-max-px that contains a box with white annulus >=
   --anchor-white-min and stone-like (min side >= --min-side-px px,
   aspect <= --max-aspect, granite-gray fraction >= --min-grain-frac
   with S<45 & 90<V<235, red or yellow handle pixels >=
   --min-handle-px). Other boxes may share the frame (a parked house
   stone, a stone tip at the edge) up to --anchor-max-stones total
   (0 = unlimited; more stones on screen makes a throw less likely).
   A sole box within 2 px of the frame edge is a half stone (a cleanup
   close-up, not a throw) and is rejected. Clips without such a frame
   produce no window.
3. DEDUP pass 1 — continuation: skip an anchor at frame 1/2 when the
   previous clip (in video order) also has an anchor frame — the top
   view was already visible in the throw just captured.
4. DEDUP pass 2 — near-contiguous: drop a window starting within
   DEDUP_GAP_TOLERANCE samples after the previous kept anchor — the
   same throw re-shown across a broadcast camera cut, in an aftermath
   shot, or in an instant replay; two distinct throws are never this
   close (the tolerance stays well inside that bound).
5. DEDUP pass 3 — top-view count: drop a window containing >= 2 strict
   top-view frames (a slow stone whose top view was already visible
   earlier in the window; the throw was captured by an earlier window).

Each kept window becomes <output-dir>/win_NNN/ with frame_0001..
frame_0010 hardlinked from the source clips, plus manifest.json (config,
skip lists, per-window provenance, label coverage when labels.json
exists). Existing win_* dirs and manifest.json in the output dir are
removed first, so reruns rebuild deterministically.

Examples:
  python stone_motion.py runs/<run_dir> --save-boxes   # GPU, once
  python throw_windows.py runs/<run_dir>
  python throw_windows.py runs/<run_dir> --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import cv2


if TYPE_CHECKING:
    import numpy as np

from sheet_check import (
    DEFAULT_RING_RGB,
    annulus_white,
    frame_qualifies,
    house_aerial,
    house_ellipse,
    house_px_count,
)
from stone_filter import read_labels


RING_COLORS_FILENAME = "ring_colors.json"


def clip_num(key: str) -> int:
    """Numeric suffix of a clip key ('clip_042' -> 42)."""
    return int(key.rsplit("_", 1)[1])


def global_frame(clip_key: str, frame: int) -> int:
    """Global 1-based frame index: clip n, frame f -> n * 10 + f."""
    return clip_num(clip_key) * 10 + frame


# A sole box closer than this to any frame edge is a half stone.
EDGE_TOUCH_PX = 2

# Pass-2 dedup tolerance, in samples (~1 s each): a window starting this
# far after the previous kept anchor is the same throw re-shown (camera
# cut, aftermath shot, or instant replay) — two distinct throws are
# never closer than ~20 s.
DEDUP_GAP_TOLERANCE = 3


def sole_box_at_edge(img: np.ndarray, box: list[float]) -> bool:
    """True when the box is within EDGE_TOUCH_PX of any frame edge.

    A half stone filling the shot is a cleanup or stowing close-up,
    never a throw — a release is always framed with margin around the
    stone.
    """
    x1, y1, x2, y2 = (int(v) for v in box)
    img_h, img_w = img.shape[:2]
    return min(x1, y1, img_w - x2, img_h - y2) < EDGE_TOUCH_PX


def anchor_box_index(
    img: np.ndarray, xyxy: list[list[float]], args: argparse.Namespace
) -> int:
    """Index of the box passing the strict anchor test, else -1.

    Any stone-like box on open ice may anchor — other boxes may share
    the frame (a parked house stone, a stone tip at the edge), up to
    --anchor-max-stones total (0 = unlimited). A frame whose ONLY box
    touches the frame edge is a half stone filling the shot and cannot
    anchor.
    """
    if not xyxy:
        return -1
    max_stones = args.anchor_max_stones
    if max_stones > 0 and len(xyxy) > max_stones:
        return -1
    for i, box in enumerate(xyxy):
        if len(xyxy) == 1 and sole_box_at_edge(img, box):
            continue
        if annulus_white(img, box, args.expand) < args.anchor_white_min:
            continue
        if not stone_like(
            img,
            box,
            args.min_side_px,
            args.max_aspect,
            args.min_grain_frac,
            args.min_handle_px,
        ):
            continue
        return i
    return -1


def stone_like(
    img: np.ndarray,
    box: list[float],
    min_side_px: int,
    max_aspect: float,
    min_grain_frac: float,
    min_handle_px: int,
) -> bool:
    """True when the box crop looks like a curling stone on ice.

    A near-square granite body (gray fraction >= min_grain_frac) with a
    red or yellow handle (>= min_handle_px px). Rejects whistles and
    lanyards (tiny circles on white jackets), broom heads, scoreboard
    dots, and flat stone+stick merges (high aspect).
    """
    x1, y1, x2, y2 = (int(v) for v in box)
    bw, bh = max(x2 - x1, 1), max(y2 - y1, 1)
    if min(bw, bh) < min_side_px:
        return False
    if max(bw, bh) / min(bw, bh) > max_aspect:
        return False
    crop = img[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    red_px = int((((h < 10) | (h > 170)) & (s > 90) & (v > 60)).sum())
    yel_px = int(((h >= 15) & (h <= 38) & (s > 90) & (v > 120)).sum())
    if max(red_px, yel_px) < min_handle_px:
        return False
    grain_frac = float(((s < 45) & (v > 90) & (v < 235)).mean())
    return grain_frac >= min_grain_frac


def frame_features(
    img: np.ndarray, xyxy: list[list[float]], args: argparse.Namespace
) -> tuple[int, bool, bool]:
    """Per-frame features: (house px, stage-1 qualifies, strict anchor).

    The strict anchor test is the full top-view check: house cap plus a
    box with white annulus >= --anchor-white-min that is stone-like;
    other boxes may share the frame up to --anchor-max-stones, and a
    sole edge-touching box (half stone) never anchors. In structural
    mode "house visible" means an aerial house structure was detected
    on this frame OR the full house is visible in perspective view
    (ellipse-aware concentric check) OR the per-match ring window
    counts more px than the stage threshold in its center band — the
    last term catches houses that are prominent but cut off by the
    frame edge, which the aerial detector (edge-touch filter) cannot
    see.
    """
    if args.house_mode == "structural":
        hs = house_aerial(img) is not None
        he = not hs and house_ellipse(img) is not None
        hp = house_px_count(
            img, args.anchor_ring_rgb, args.anchor_x_lo, args.anchor_x_hi
        )
        house_vis = hs or he or hp > args.qual_max_px
        qual = (
            bool(xyxy)
            and not house_vis
            and frame_qualifies(
                img,
                xyxy,
                args.iso_dist,
                args.expand,
                args.gate_white_min,
                args.qual_max_px,
                house_vis=house_vis,
            )
        )
        strict = (
            not (hs or he or hp > args.anchor_house_max_px)
            and anchor_box_index(img, xyxy, args) >= 0
        )
        return hp, qual, strict
    hp = house_px_count(img, args.ring_rgb, args.x_lo, args.x_hi)
    qual = (
        bool(xyxy)
        and hp <= args.qual_max_px
        and frame_qualifies(
            img,
            xyxy,
            args.iso_dist,
            args.expand,
            args.gate_white_min,
            args.qual_max_px,
            args.ring_rgb,
            args.x_lo,
            args.x_hi,
        )
    )
    strict = (
        hp <= args.anchor_house_max_px
        and anchor_box_index(img, xyxy, args) >= 0
    )
    return hp, qual, strict


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the throw-window build."""
    parser = argparse.ArgumentParser(
        description="Anchor-aligned throw windows.",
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
        "--iso-dist",
        type=float,
        default=200.0,
        help=(
            "a stone is 'lone' when no other box is within this many px "
            "(default 200; tuned on the China-Canada match)"
        ),
    )
    parser.add_argument(
        "--expand",
        type=float,
        default=1.6,
        help=(
            "annulus outer size as a multiple of the box half-extent "
            "(default 1.6)"
        ),
    )
    parser.add_argument(
        "--gate-white-min",
        type=float,
        default=0.7,
        help=(
            "stage-1 keep gate: minimum white-ice fraction in the "
            "annulus (default 0.7)"
        ),
    )
    parser.add_argument(
        "--anchor-white-min",
        type=float,
        default=0.9,
        help=(
            "stage-2 anchor: minimum white-ice fraction in the annulus "
            "(default 0.9 — strict top view on open ice)"
        ),
    )
    parser.add_argument(
        "--qual-max-px",
        type=int,
        default=15000,
        help=(
            "stage-1 keep gate: max house-blue px in the center band for "
            "a frame to count as qualifying (default 15000; logo <= ~8k, "
            "house arc >= ~50k)"
        ),
    )
    parser.add_argument(
        "--anchor-house-max-px",
        type=int,
        default=10000,
        help=(
            "stage-2 anchor: max house-blue px in the center band — the "
            "anchor must be BEFORE the target comes into view (default "
            "10000)"
        ),
    )
    parser.add_argument(
        "--anchor-max-stones",
        type=int,
        default=3,
        help=(
            "stage-2 anchor: max YOLO boxes in an anchor frame (0 = "
            "unlimited; default 3 — more stones on screen makes a throw"
            " less likely)"
        ),
    )
    parser.add_argument(
        "--ring-rgb",
        default=None,
        metavar="RMAX,GMIN,GMAX,BMIN",
        help=(
            "house-ring pixel bounds for a non-standard ring color "
            "(default 60,90,180,200 = Beijing 2022 blue; overrides "
            f"{RING_COLORS_FILENAME} if present)"
        ),
    )
    parser.add_argument(
        "--house-mode",
        choices=("auto", "structural"),
        default="auto",
        help=(
            "force structural aerial house detection, ignoring the ring "
            f"color window and {RING_COLORS_FILENAME} (default auto: "
            "--ring-rgb > ring_colors.json > Beijing default)"
        ),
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
        help=(
            "stone-like: min granite-gray fraction of the box crop "
            "(S<45, 90<V<235; default 0.30)"
        ),
    )
    parser.add_argument(
        "--min-handle-px",
        type=int,
        default=400,
        help=(
            "stone-like: min red-or-yellow handle pixels in the box crop "
            "(default 400)"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        metavar="DIR",
        help="window output dir (default <run_dir>/throw_windows)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print resolved settings and clip counts; do not load images",
    )
    return parser.parse_args()


def resolve_ring_config(run_dir: Path, args: argparse.Namespace) -> None:
    """Pick the house-detection config; sets attributes on args.

    Priority: --house-mode structural (forced) > --ring-rgb (explicit)
    > <run_dir>/ring_colors.json (written by ring_probe.py) > the
    Beijing 2022 default window. Sets args.ring_rgb, args.x_lo,
    args.x_hi, args.house_mode ("rgb" or "structural"), the anchor
    ring gate (args.anchor_ring_rgb, args.anchor_x_lo/x_hi — in rgb
    mode identical to the ring window) and args.ring_source.
    """
    if args.house_mode == "structural":
        # Forced structural without a probe file: fall back to the
        # Beijing default window for the partial-house px gate.
        args.ring_source = "forced (--house-mode structural)"
        args.ring_rgb = DEFAULT_RING_RGB
        args.x_lo, args.x_hi = 0.25, 0.75
        args.anchor_ring_rgb = DEFAULT_RING_RGB
        args.anchor_x_lo, args.anchor_x_hi = 0.25, 0.75
        return
    x_lo, x_hi = 0.25, 0.75
    ring_rgb: tuple[int, int, int, int] | None = None
    if args.ring_rgb:
        try:
            r_max, g_min, g_max, b_min = (
                int(p) for p in args.ring_rgb.split(",")
            )
        except ValueError:
            sys.exit("error: --ring-rgb expects RMAX,GMIN,GMAX,BMIN")
        ring_rgb = (r_max, g_min, g_max, b_min)
        args.ring_source = "--ring-rgb"
    else:
        rc_path = run_dir / RING_COLORS_FILENAME
        if rc_path.is_file():
            try:
                doc = json.loads(rc_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                print(f"warning: {rc_path.name} unreadable — defaults")
                doc = {}
            mode = doc.get("mode")
            rgb = doc.get("ring_rgb")
            if (
                mode == "rgb"
                and isinstance(rgb, list)
                and len(rgb) == 4
                and all(isinstance(v, int) for v in rgb)
            ):
                ring_rgb = (rgb[0], rgb[1], rgb[2], rgb[3])
                band = doc.get("band")
                if (
                    isinstance(band, list)
                    and len(band) == 2
                    and 0.0 < float(band[0]) < float(band[1]) < 1.0
                ):
                    x_lo, x_hi = float(band[0]), float(band[1])
                args.ring_source = (
                    f"{RING_COLORS_FILENAME} "
                    f"(R<{rgb[0]}, {rgb[1]}<G<{rgb[2]}, B>{rgb[3]})"
                )
            elif mode == "structural":
                anchor_win = doc.get("anchor_window")
                if (
                    isinstance(anchor_win, list)
                    and len(anchor_win) == 4
                    and all(isinstance(v, int) for v in anchor_win)
                ):
                    args.anchor_ring_rgb = (
                        anchor_win[0],
                        anchor_win[1],
                        anchor_win[2],
                        anchor_win[3],
                    )
                    args.ring_source = (
                        f"{RING_COLORS_FILENAME}: structural aerial "
                        f"detection + px gate "
                        f"(R<{anchor_win[0]}, {anchor_win[1]}<G"
                        f"<{anchor_win[2]}, B>{anchor_win[3]})"
                    )
                else:  # probe file predates the anchor gate
                    derived = doc.get("derived_window_rgb")
                    args.anchor_ring_rgb = (
                        tuple(derived)
                        if isinstance(derived, list) and len(derived) == 4
                        else DEFAULT_RING_RGB
                    )
                    args.ring_source = (
                        f"{RING_COLORS_FILENAME}: structural aerial detection"
                    )
                band = doc.get("anchor_band")
                if (
                    isinstance(band, list)
                    and len(band) == 2
                    and 0.0 < float(band[0]) < float(band[1]) < 1.0
                ):
                    args.anchor_x_lo, args.anchor_x_hi = (
                        float(band[0]),
                        float(band[1]),
                    )
                else:
                    args.anchor_x_lo, args.anchor_x_hi = 0.35, 0.65
                args.house_mode = "structural"
                args.ring_rgb = DEFAULT_RING_RGB
                args.x_lo, args.x_hi = x_lo, x_hi
                return
            else:
                print(
                    f"note: {rc_path.name} mode={mode!r} — "
                    "default ring window kept"
                )
        if ring_rgb is None:
            ring_rgb = DEFAULT_RING_RGB
            args.ring_source = "default (Beijing 2022 blue)"
    # Every path above assigns a non-None ring_rgb (or returned early).
    args.house_mode = "rgb"
    args.ring_rgb = ring_rgb
    args.x_lo, args.x_hi = x_lo, x_hi
    # In rgb mode the partial-house gate IS the ring window.
    args.anchor_ring_rgb = ring_rgb
    args.anchor_x_lo, args.anchor_x_hi = x_lo, x_hi


def main() -> None:
    """Scan frames, pick anchors, dedup, and build the window dirs."""
    args = parse_args()
    run_dir = Path(args.run_dir).expanduser()
    boxes_path = args.boxes or run_dir / "frame_boxes.json"
    if not boxes_path.is_file():
        sys.exit(
            f"error: {boxes_path} not found — "
            "run stone_motion.py --save-boxes first"
        )
    all_boxes = json.loads(boxes_path.read_text(encoding="utf-8"))
    resolve_ring_config(run_dir, args)
    order = sorted(all_boxes, key=clip_num)
    by_num = {clip_num(k): k for k in order}
    n_frames_total = sum(len(v) for v in all_boxes.values())
    print(
        f"{len(order)} clips | {n_frames_total} frames | "
        f"gate: white>={args.gate_white_min:g} house<="
        f"{args.qual_max_px}px | anchor: white>={args.anchor_white_min:g} "
        f"house<={args.anchor_house_max_px}px stones<="
        f"{args.anchor_max_stones or 'any'} | ring: {args.ring_source}"
    )
    if args.dry_run:
        print("dry run — no images loaded")
        return

    # --- single pass over all frames ---------------------------------
    nq: dict[str, int] = {}
    strict: dict[str, list[int]] = {}
    for i, key in enumerate(order, 1):
        q = 0
        st: list[int] = []
        for f, xyxy in enumerate(all_boxes[key], 1):
            img = cv2.imread(str(run_dir / key / f"frame_{f:04d}.jpg"))
            if img is None:
                print(f"warning: cannot read {key}/frame_{f:04d}.jpg")
                continue
            _hp, qual, s = frame_features(img, xyxy, args)
            if qual:
                q += 1
            if s:
                st.append(f)
        nq[key] = q
        strict[key] = st
        mark = f"qual={q}"
        if st:
            mark += f" strict=[{','.join(map(str, st))}]"
        print(f"[{i}/{len(order)}] {key} -> {mark}")

    # --- stage 1: keep gate (clip or next clip qualifies) ------------
    kept = set()
    for i, key in enumerate(order):
        nxt = order[i + 1] if i + 1 < len(order) else None
        if nq[key] > 0 or (nxt is not None and nq[nxt] > 0):
            kept.add(key)
    cands = [k for k in order if k in kept and strict[k]]

    # --- dedup pass 1: continuation (anchor at f1/f2 after a throw) --
    cont_skips: list[dict[str, int | str]] = []
    surv: list[str] = []
    for k in cands:
        fq = min(strict[k])
        prev_key = by_num.get(clip_num(k) - 1)
        if fq <= 2 and prev_key is not None and strict.get(prev_key):
            cont_skips.append({"clip": k, "first_top_view_frame": fq})
        else:
            surv.append(k)

    # --- dedup pass 2: near-contiguous with previous kept -----------
    dup_skips: list[dict[str, int | str]] = []
    kept2: list[str] = []
    prev_k: str | None = None
    for k in sorted(surv, key=lambda c: global_frame(c, min(strict[c]))):
        g = global_frame(k, min(strict[k]))
        if (
            prev_k is not None
            and g - 9
            <= global_frame(prev_k, min(strict[prev_k])) + DEDUP_GAP_TOLERANCE
        ):
            dup_skips.append(
                {
                    "clip": k,
                    "first_top_view_frame": min(strict[k]),
                    "duplicate_of_clip": prev_k,
                }
            )
        else:
            kept2.append(k)
            prev_k = k

    # --- dedup pass 3: >= 2 strict top-view frames in the window ----
    strict_g = {global_frame(k, f) for k in order for f in strict[k]}
    tv_skips: list[dict[str, int | str]] = []
    final: list[str] = []
    for k in kept2:
        g = global_frame(k, min(strict[k]))
        tv = sum(1 for h in range(g - 9, g + 1) if h in strict_g)
        if tv >= 2:
            tv_skips.append(
                {
                    "clip": k,
                    "first_top_view_frame": min(strict[k]),
                    "top_view_frames_in_window": tv,
                }
            )
        else:
            final.append(k)

    # --- build window dirs + manifest --------------------------------
    final.sort(key=lambda c: global_frame(c, min(strict[c])))
    out_dir = args.output_dir or run_dir / "throw_windows"
    if out_dir.exists():
        for d in sorted(out_dir.glob("win_*")):
            shutil.rmtree(d)
        old_man = out_dir / "manifest.json"
        if old_man.is_file():
            old_man.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)

    labels = read_labels(run_dir)
    windows: list[dict[str, object]] = []
    covered_all: set[str] = set()
    for i, k in enumerate(final, 1):
        fq = min(strict[k])
        g = global_frame(k, fq)
        src = list(range(max(1, g - 9), g + 1))
        wdir = out_dir / f"win_{i:03d}"
        wdir.mkdir(parents=True)
        for j, h in enumerate(src, 1):
            ck = by_num.get((h - 1) // 10)
            if ck is None:
                print(f"warning: no clip for global frame {h}")
                continue
            cf = (h - 1) % 10 + 1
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
            clo = clip_num(c) * 10 + 1
            chi = clo + 9
            if max(g - 9, clo) <= min(g, chi):
                covered.append(c)
        covered_all.update(covered)
        windows.append(
            {
                "window": f"win_{i:03d}",
                "from_clip": k,
                "first_top_view_frame": fq,
                "anchor_global_frame": g,
                "source_frames": src,
                "labeled_clips_covered": covered,
            }
        )
        print(f"win_{i:03d} <- {k} f{fq} (g={g})")

    doc = {
        "config": {
            "iso_dist": args.iso_dist,
            "expand": args.expand,
            "stage1_gate_white_min": args.gate_white_min,
            "anchor_white_min": args.anchor_white_min,
            "qual_max_px": args.qual_max_px,
            "anchor_house_max_px": args.anchor_house_max_px,
            "anchor_max_stones": args.anchor_max_stones,
            "ring_source": args.ring_source,
            "ring_mode": args.house_mode,
            "ring_rgb": list(args.ring_rgb),
            "ring_band": [args.x_lo, args.x_hi],
            "anchor_ring_rgb": list(args.anchor_ring_rgb),
            "anchor_ring_band": [args.anchor_x_lo, args.anchor_x_hi],
            "half_stone_edge_drop_px": EDGE_TOUCH_PX,
            "stone_like": {
                "min_side_px": args.min_side_px,
                "max_aspect": args.max_aspect,
                "min_grain_frac": args.min_grain_frac,
                "min_handle_px": args.min_handle_px,
                "note": (
                    "anchor box must be a near-square stone: min side >="
                    " 50px, aspect <= 1.8, granite-gray fraction >= 0.30"
                    " (S<45, 90<V<235), and red or yellow handle pixels"
                    " >= 400"
                ),
            },
            "dedup_continuation": (
                "skip anchor if at f1/f2 and previous clip has an"
                " anchor-qual frame"
            ),
            "dedup_shared_frame": (
                f"drop a window starting within {DEDUP_GAP_TOLERANCE}"
                " samples after the previous kept anchor (same throw"
                " re-shown: camera cut, aftermath shot, or instant"
                " replay)"
            ),
            "dedup_top_view_count": (
                "drop a window containing >= 2 strict top-view frames"
                " (the top view was already visible earlier in the"
                " window -> slow-shot continuation of an already-"
                "captured throw)"
            ),
            "rule": (
                f"stage 1: A4a gate at white>={args.gate_white_min:g};"
                " stage 2: anchor = first frame of kept clip with a"
                f" stone box on open ice (house_px<="
                f"{args.anchor_house_max_px}, white@{args.expand:g}>="
                f"{args.anchor_white_min:g}) that is stone-like; other"
                " boxes may share the frame up to"
                f" {args.anchor_max_stones or 'any'} total (0 = no cap);"
                " a sole box within"
                f" {EDGE_TOUCH_PX} px of a frame edge (half stone) is"
                " rejected; window = 9 frames before anchor + anchor;"
                " then three dedup passes: (1) skip anchor at"
                " f1/f2 when previous clip has an anchor-qual frame,"
                f" (2) drop windows starting within {DEDUP_GAP_TOLERANCE}"
                " samples after the previous kept anchor (same throw"
                " re-shown), (3) drop windows with >= 2 strict top-view"
                " frames"
            ),
        },
        "n_kept": len(kept),
        "n_windows": len(windows),
        "continuation_skips": cont_skips,
        "duplicate_frame_skips": dup_skips,
        "top_view_count_skips": tv_skips,
        "windows": windows,
    }
    man_path = out_dir / "manifest.json"
    man_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    print(
        f"\nkept {len(kept)}/{len(order)} clips | anchors in {len(cands)}"
        f" | pass1 -{len(cont_skips)} | pass2 -{len(dup_skips)}"
        f" | pass3 -{len(tv_skips)} -> {len(windows)} windows"
    )
    if labels:
        all_labeled = [c for c in labels if labels[c]]
        missed = [
            c
            for c in sorted(all_labeled, key=clip_num)
            if c not in covered_all
        ]
        print(
            f"labels covered: {len(covered_all)}/{len(all_labeled)}"
            + (f" | uncovered: {', '.join(missed)}" if missed else "")
        )
    print(f"windows -> {out_dir} | manifest -> {man_path}")


if __name__ == "__main__":
    main()
