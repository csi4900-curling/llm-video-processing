#!/usr/bin/env python3
"""Top-view lone-stone-on-open-sheet prefilter (TODO.md P0, candidate A4).

The user's rule, implemented with YOLO boxes + plain pixel checks (no new
model): a FRAME qualifies when

1. it has a LONE stone — some box with no other stone box within
   --iso-dist px of its centroid (racked/house stones cluster), and
2. the annulus around that stone is PRIMARILY WHITE ICE — top view on the
   sheet, not a close-up (>= --white-min fraction of min-channel > 170 in
   the ring between the box and an --expand-times enlarged box), and
3. the house CIRCLE/TARGET is NOT visible — "stop when the target comes
   into view". The Beijing 2022 house has a saturated blue outer ring
   (mean RGB ~ (5,127,228)); boards (~ (104,128,178)) and the on-ice
   Paralympic logo (<= ~8k such px) are far below the --house-max-px
   threshold of house-blue pixels in the frame's center band.

A CLIP is kept when it qualifies OR the NEXT clip qualifies ("go back
one": a stone gliding in clip X was released in clip X-1). Skipped clips
are never sent to the LLM, so false skips (labeled throws that get
skipped) must stay 0. Three variants are reported: A4a counts qualifying
frames per frame (frames after the target appears simply don't count);
A4b disqualifies a whole clip when ANY house frame occurs in it; A4c
disqualifies only on INTERIOR house frames — house frames in the first/
last --boundary-tol frames are boundary artifacts (release-end views,
the circle just entering frame) — and lets the next clip count by its
own qualifying frames. Tested configs: PREFILTER_ANALYSIS.md.

Runs offline on <run_dir>/frame_boxes.json (from stone_motion.py
--save-boxes) + the extracted frames — no GPU.

Examples:
  python sheet_check.py runs/<run_dir>
  python sheet_check.py runs/<run_dir> --clips clip_241,clip_242,clip_243
  # tuned aggressive A4c (PREFILTER_ANALYSIS.md option 3):
  python sheet_check.py runs/<run_dir> --white-min 0.95 \
      --qual-max-px 8000 --boundary-tol 3
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypedDict

import cv2
import numpy as np

from stone_filter import read_labels


OUTPUT_FILENAME = "sheet_check.json"


# Beijing 2022 outer ring ~ (5,127,228): R < R_MAX, G_MIN < G < G_MAX,
# B > B_MIN. These bounds are at the precision limit for this footage —
# widening any of them flips house/ice decisions on ~15-25% of frames
# (boards and arena background share the blue hue family). For a match
# with a different ring color, pass --ring-rgb R_MAX,G_MIN,G_MAX,B_MIN.
DEFAULT_RING_RGB = (60, 90, 180, 200)


def house_px_count(
    img: np.ndarray,
    ring_rgb: tuple[int, int, int, int] = DEFAULT_RING_RGB,
    x_lo: float = 0.25,
    x_hi: float = 0.75,
) -> int:
    """Count saturated house-ring pixels in the frame's center band.

    The default window targets the Beijing 2022 blue ring
    (~ (5,127,228)): R<60, 90<G<180, B>200. The on-ice logo stays below
    ~8k such px; boards are a duller blue that fails R < 60; a visible
    house arc contributes >= ~50k. ring_rgb overrides the bounds for
    non-standard ring colors (see DEFAULT_RING_RGB note); x_lo/x_hi
    narrow the center band (ring_probe.py may validate a narrower one).
    """
    r_max, g_min, g_max, b_min = ring_rgb
    _, w_img = img.shape[:2]
    b = img[:, :, 0].astype(int)
    g = img[:, :, 1].astype(int)
    r = img[:, :, 2].astype(int)
    c1, c2 = int(w_img * x_lo), int(w_img * x_hi)
    return int(
        np.count_nonzero(
            (r[:, c1:c2] < r_max)
            & (g[:, c1:c2] > g_min)
            & (g[:, c1:c2] < g_max)
            & (b[:, c1:c2] > b_min)
        )
    )


def house_visible(
    img: np.ndarray,
    house_max_px: int,
    ring_rgb: tuple[int, int, int, int] = DEFAULT_RING_RGB,
    x_lo: float = 0.25,
    x_hi: float = 0.75,
) -> bool:
    """True when the house target is in view (check 3)."""
    return house_px_count(img, ring_rgb, x_lo, x_hi) > house_max_px


def frame_qualifies(
    img: np.ndarray,
    xyxy: list[list[float]],
    iso_dist: float,
    expand: float,
    white_min: float,
    house_max_px: int,
    ring_rgb: tuple[int, int, int, int] = DEFAULT_RING_RGB,
    x_lo: float = 0.25,
    x_hi: float = 0.75,
    *,
    house_vis: bool | None = None,
) -> bool:
    """Apply the three frame-level checks to one frame's boxes.

    house_vis pre-computes check 3 (structural mode in throw_windows);
    when None it is derived from the ring pixel count as usual.
    """
    if not xyxy:
        return False
    if house_vis is None:
        house_vis = house_visible(img, house_max_px, ring_rgb, x_lo, x_hi)
    if house_vis:
        return False
    cents = [((x[0] + x[2]) / 2.0, (x[1] + x[3]) / 2.0) for x in xyxy]
    # Check 1: lone stones; check 2: white annulus around the best one.
    best_white = 0.0
    for i, (cx, cy) in enumerate(cents):
        if any(
            np.hypot(cx - ox, cy - oy) < iso_dist
            for j, (ox, oy) in enumerate(cents)
            if j != i
        ):
            continue
        white = annulus_white(img, xyxy[i], expand)
        best_white = max(best_white, white)
    return best_white >= white_min


def annulus_white(img: np.ndarray, box: list[float], expand: float) -> float:
    """Fraction of near-white ice pixels in the ring around a stone box."""
    x1, y1, x2, y2 = (int(v) for v in box)
    w, h = max(x2 - x1, 1), max(y2 - y1, 1)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    img_h, img_w = img.shape[:2]
    ox1 = max(0, int(cx - w * expand))
    oy1 = max(0, int(cy - h * expand))
    ox2 = min(img_w, int(cx + w * expand))
    oy2 = min(img_h, int(cy + h * expand))
    if ox2 - ox1 < 4 or oy2 - oy1 < 4:
        return 0.0
    region = img[oy1:oy2, ox1:ox2]
    mask = np.ones(region.shape[:2], bool)
    ix1 = max(0, int(x1 - ox1 - w * 0.1))
    iy1 = max(0, int(y1 - oy1 - h * 0.1))
    ix2 = min(region.shape[1], int(x2 - ox1 + w * 0.1))
    iy2 = min(region.shape[0], int(y2 - oy1 + h * 0.1))
    mask[iy1:iy2, ix1:ix2] = False
    px = region[mask]
    if not len(px):
        return 0.0
    return float((px.min(axis=1) > 170).mean())


class AerialBand(TypedDict):
    """Saturation/brightness stats of one radial band around a house."""

    n: float
    sat: float
    bright: float
    med_bgr: list[float]


def _aerial_band(
    img: np.ndarray, cx: float, cy: float, r0: float, r1: float
) -> AerialBand | None:
    """Saturation/brightness stats of a radial band around (cx, cy)."""
    h_img, w_img = img.shape[:2]
    yy, xx = np.mgrid[0:h_img, 0:w_img]
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    m = (d >= r0) & (d <= r1)
    if int(m.sum()) < 50:
        return None
    px = img[m].astype(int)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[m].astype(int)
    return AerialBand(
        n=float(int(m.sum())),
        sat=float((hsv[:, 1] > 80).mean()),
        bright=float((px.min(axis=1) > 140).mean()),
        med_bgr=[float(v) for v in np.median(px, axis=0)],
    )


def house_aerial(img: np.ndarray, min_score: int = 3) -> dict[str, Any] | None:
    """Detect a top-down (aerial) view of the house target.

    Color-agnostic: finds a large saturated annulus that does not touch
    the frame edge (boards and arena background always run to the edge)
    and verifies the concentric band structure — outer band saturated
    (12-foot ring), middle band white ice (8-foot), inner band saturated
    (4-foot circle). Needed for broadcasts whose boards share the ring's
    hue family, where no RGB window can separate them (Milano 2026).

    Returns {"center", "radius", "bands", "score"} on a half-resolution
    copy (radii/center in half-res px) when score >= min_score, else
    None. ~10 ms/frame at 1080p.
    """
    h_img, w_img = img.shape[:2]
    small = cv2.resize(img, (w_img // 2, h_img // 2))
    sh, sw = small.shape[:2]
    scale = sw / 960.0  # thresholds tuned at 1920-wide footage
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    mask = ((hsv[:, :, 1] > 80) & (hsv[:, :, 2] > 60)).astype(np.uint8) * 255
    ksize = max(3, int(15 * scale) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    n_cc, lab, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    best: tuple[int, dict[str, object]] | None = None
    for i in range(1, n_cc):
        x, y, bw, bh, area = stats[i]
        if area < 6000 * scale * scale:
            continue
        if x == 0 or y == 0 or x + bw >= sw or y + bh >= sh:
            continue
        comp = (lab == i).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(
            comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        c = max(cnts, key=cv2.contourArea)
        closed = True
        per = cv2.arcLength(c, closed)
        circ = 4 * np.pi * cv2.contourArea(c) / max(per * per, 1e-6)
        if circ < 0.55:
            continue
        (cx, cy), _ = cv2.minEnclosingCircle(c)
        rad = float(
            np.sqrt(((c[:, 0, 0] - cx) ** 2 + (c[:, 0, 1] - cy) ** 2).mean())
        )
        if not (60 * scale <= rad <= 300 * scale):
            continue
        if not (0.15 * sw < cx < 0.85 * sw and 0.1 * sh < cy < 0.9 * sh):
            continue
        outer = _aerial_band(small, cx, cy, rad * 0.78, rad * 0.97)
        mid = _aerial_band(small, cx, cy, rad * 0.52, rad * 0.64)
        inner = _aerial_band(small, cx, cy, rad * 0.22, rad * 0.36)
        if outer is None or mid is None or inner is None:
            continue
        bands = {"outer": outer, "mid": mid, "inner": inner}
        # 1 point per band that shows the expected structure; a house
        # needs all three (outer saturated, mid white, inner saturated).
        pts = (
            int(outer["sat"] > 0.5)
            + int(mid["bright"] > 0.5)
            + int(inner["sat"] > 0.3)
        )
        if best is None or pts > best[0]:
            best = (
                pts,
                {
                    "center": [float(cx), float(cy)],
                    "radius": rad,
                    "bands": bands,
                    "score": pts,
                },
            )
    if best is None or best[0] < min_score:
        return None
    return best[1]


def house_ellipse(
    img: np.ndarray, min_score: int = 3
) -> dict[str, Any] | None:
    """Detect the full house target in a perspective (wide) view.

    house_aerial needs a top-down circular annulus; from the
    end-of-sheet camera the same house is a squashed ellipse that
    fails its circularity and radial-band tests. This variant fits an
    ellipse to each large saturated connected component that does not
    touch the frame edge and verifies the concentric structure in
    normalized elliptical coordinates (u = 1 at the fitted outer
    edge): outer band saturated (12-foot ring), middle band bright
    white ice (8-foot), inner band saturated (4-foot circle).

    Returns {"center", "axes", "bands", "score"} on a half-resolution
    copy (center/axes in half-res px) when score >= min_score, else
    None. ~10 ms/frame at 1080p.
    """
    h_img, w_img = img.shape[:2]
    small = cv2.resize(img, (w_img // 2, h_img // 2))
    sh, sw = small.shape[:2]
    scale = sw / 960.0  # thresholds tuned at 1920-wide footage
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    mask = ((hsv[:, :, 1] > 80) & (hsv[:, :, 2] > 60)).astype(np.uint8) * 255
    ksize = max(3, int(15 * scale) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    n_cc, lab, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    bright = small.astype(int).min(axis=2) > 140
    satpx = (hsv[:, :, 1] > 80) & (hsv[:, :, 2] > 60)
    yy, xx = np.mgrid[0:sh, 0:sw]
    best: tuple[int, dict[str, object]] | None = None
    for i in range(1, n_cc):
        x, y, bw, bh, area = stats[i]
        if area < 6000 * scale * scale:
            continue
        if x == 0 or y == 0 or x + bw >= sw or y + bh >= sh:
            continue
        cx0, cy0 = (x + bw / 2.0), (y + bh / 2.0)
        if not (0.1 * sw < cx0 < 0.9 * sw and 0.1 * sh < cy0 < 0.9 * sh):
            continue
        comp = (lab == i).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(
            comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        c = max(cnts, key=cv2.contourArea)
        if len(c) < 20:
            continue
        (cx, cy), (axis1, axis2), ang = cv2.fitEllipse(c)
        # OpenCV: the first axis lies along direction `ang`, the second
        # at ang + 90 degrees.
        a, b = axis1 / 2.0, axis2 / 2.0
        if not (60 * scale <= max(a, b) <= 320 * scale):
            continue
        if min(a, b) / max(a, b) < 0.15:
            continue
        th = math.radians(ang)
        ct, st = math.cos(th), math.sin(th)
        lx = (xx - cx) * ct + (yy - cy) * st
        ly = -(xx - cx) * st + (yy - cy) * ct
        u = np.sqrt((lx / a) ** 2 + (ly / b) ** 2)
        outer = (u >= 0.78) & (u <= 1.0)
        mid = (u >= 0.45) & (u <= 0.62)
        inner = (u >= 0.15) & (u <= 0.30)
        if (
            int(outer.sum()) < 50
            or int(mid.sum()) < 50
            or int(inner.sum()) < 50
        ):
            continue
        bands = {
            "outer": float(satpx[outer].mean()),
            "mid": float(bright[mid].mean()),
            "inner": float(satpx[inner].mean()),
        }
        # 1 point per band that shows the expected structure; a full
        # house needs all three (ring, white 8-foot, 4-foot circle).
        pts = (
            int(bands["outer"] > 0.5)
            + int(bands["mid"] > 0.5)
            + int(bands["inner"] > 0.3)
        )
        if best is None or pts > best[0]:
            best = (
                pts,
                {
                    "center": [float(cx), float(cy)],
                    "axes": [float(a), float(b)],
                    "bands": bands,
                    "score": pts,
                },
            )
    if best is None or best[0] < min_score:
        return None
    return best[1]


def house_structural(img: np.ndarray) -> bool:
    """True when the frame shows a top-down house (see house_aerial)."""
    return house_aerial(img) is not None


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the sheet-check experiment."""
    parser = argparse.ArgumentParser(
        description=("Top-view lone-stone-on-open-sheet prefilter (A4)."),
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
            "(default 1.6 — tight enough to stay clear of other stones "
            "and the house edge in mid-sheet frames)"
        ),
    )
    parser.add_argument(
        "--white-min",
        type=float,
        default=0.7,
        help=(
            "minimum fraction of white-ice pixels in the annulus (default 0.7)"
        ),
    )
    parser.add_argument(
        "--house-max-px",
        type=int,
        default=15000,
        help=(
            "house-blue px in the frame center band above which the TARGET "
            "COUNTS AS VISIBLE (a 'house frame' — drives A4b/A4c "
            "disqualification; default 15000; logo <= ~8k, house arc >= "
            "~50k)"
        ),
    )
    parser.add_argument(
        "--qual-max-px",
        type=int,
        default=None,
        help=(
            "max house-blue px for a frame to count as QUALIFYING (default "
            "= --house-max-px; lower it, e.g. 8000, to demand cleaner open "
            "ice without changing what counts as the visible target)"
        ),
    )
    parser.add_argument(
        "--boundary-tol",
        type=int,
        default=0,
        metavar="W",
        help=(
            "A4c only: ignore house frames in the first/last W frames of a "
            "clip when deciding if the target is visible (default 0; 3 = "
            "tuned on the China-Canada match)"
        ),
    )
    parser.add_argument(
        "--ring-rgb",
        default=None,
        metavar="RMAX,GMIN,GMAX,BMIN",
        help=(
            "house-ring pixel bounds for a non-standard ring color"
            " (default 60,90,180,200 = Beijing 2022 blue; the default is"
            " at the precision limit — do not widen it without retesting)"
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
        help="comma-separated clip keys to ignore in the label comparison",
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
        help="list clips/frames and resolved settings; do not load images",
    )
    return parser.parse_args()


def main() -> None:
    """Score frames, apply the keep-clip-and-next rule, compare vs labels."""
    args = parse_args()
    run_dir = Path(args.run_dir).expanduser()
    boxes_path = args.boxes or run_dir / "frame_boxes.json"
    if not boxes_path.is_file():
        sys.exit(
            f"error: {boxes_path} not found — "
            "run stone_motion.py --save-boxes first"
        )
    all_boxes = json.loads(boxes_path.read_text(encoding="utf-8"))
    labels = read_labels(run_dir)
    excluded: set[str] = set()
    if args.exclude:
        excluded = {c.strip() for c in args.exclude.split(",") if c.strip()}
        labels = {k: v for k, v in labels.items() if k not in excluded}
    if args.clips:
        wanted = {c.strip() for c in args.clips.split(",") if c.strip()}
        all_boxes = {k: v for k, v in all_boxes.items() if k in wanted}
    order = sorted(all_boxes, key=lambda k: int(k.rsplit("_", 1)[1]))
    qual_hmax = (
        args.qual_max_px if args.qual_max_px is not None else args.house_max_px
    )
    if args.ring_rgb:
        try:
            r_max, g_min, g_max, b_min = (
                int(p) for p in args.ring_rgb.split(",")
            )
        except ValueError:
            sys.exit("error: --ring-rgb expects RMAX,GMIN,GMAX,BMIN")
        ring_rgb: tuple[int, int, int, int] = (r_max, g_min, g_max, b_min)
    else:
        ring_rgb = DEFAULT_RING_RGB
    extra = (
        ""
        if ring_rgb == DEFAULT_RING_RGB
        else (f" ring_rgb={','.join(map(str, ring_rgb))}")
    )
    print(
        f"{len(order)} clips | iso_dist={args.iso_dist:g} "
        f"expand={args.expand:g} white_min={args.white_min:g} "
        f"house_max_px={args.house_max_px} qual_max_px={qual_hmax} "
        f"boundary_tol={args.boundary_tol}{extra}"
    )
    if args.dry_run:
        print("dry run — no images loaded")
        return

    qual: dict[str, int] = {}
    house: dict[str, int] = {}
    house_idx: dict[str, list[int]] = {}
    for i, key in enumerate(order, 1):
        n_q = 0
        hv_frames: list[int] = []
        for f, xyxy in enumerate(all_boxes[key], 1):
            img = cv2.imread(str(run_dir / key / f"frame_{f:04d}.jpg"))
            if img is None:
                continue
            if house_visible(img, args.house_max_px, ring_rgb):
                hv_frames.append(f)
            elif frame_qualifies(
                img,
                xyxy,
                args.iso_dist,
                args.expand,
                args.white_min,
                qual_hmax,
                ring_rgb,
            ):
                n_q += 1
        qual[key] = n_q
        house[key] = len(hv_frames)
        house_idx[key] = hv_frames
        mark = f"QUALIFIES ({n_q} frames)" if n_q else "no"
        if hv_frames:
            mark += f" [{len(hv_frames)} house frames]"
        print(f"[{i}/{len(order)}] {key} -> {mark}")

    n = len(order)

    def keep_a4a(k: str, i: int) -> bool:
        # Per-frame semantics: qualifying frames before the target appears
        # count; frames after it does not. Keep X or the next clip's
        # predecessor ("go back one").
        return qual[k] > 0 or (i + 1 < n and qual[order[i + 1]] > 0)

    def keep_a4b(k: str, i: int) -> bool:
        # Clip-level stop: any house frame disqualifies the whole clip.
        strict = qual[k] > 0 and house[k] == 0
        nxt = order[i + 1] if i + 1 < n else None
        return strict or (
            nxt is not None and qual[nxt] > 0 and house[nxt] == 0
        )

    def keep_a4c(k: str, i: int) -> bool:
        # Clip-level stop with boundary tolerance W = --boundary-tol:
        # only INTERIOR house frames (W < f <= n_frames - W) disqualify;
        # house frames in the first/last W frames are boundary artifacts.
        # The next clip counts by its own qualifying frames.
        n_f = len(all_boxes[k])
        interior = any(
            args.boundary_tol < f <= n_f - args.boundary_tol
            for f in house_idx[k]
        )
        strict = qual[k] > 0 and not interior
        nxt = order[i + 1] if i + 1 < n else None
        return strict or (nxt is not None and qual[nxt] > 0)

    rules: dict[str, dict] = {}
    for name, keep_fn in (
        ("A4a_per_frame", keep_a4a),
        ("A4b_clip_stop", keep_a4b),
        ("A4c_boundary", keep_a4c),
    ):
        skipped = [k for i, k in enumerate(order) if not keep_fn(k, i)]
        false = [k for k in skipped if labels.get(k)]
        rules[name] = {
            "n_skipped": len(skipped),
            "skip_rate_pct": round(100 * len(skipped) / n, 1) if n else 0.0,
            "false_skips": false,
        }
    print()
    for name, st in rules.items():
        print(
            f"{name}: skip {st['n_skipped']}/{n} "
            f"({st['skip_rate_pct']}%), false skips: {len(st['false_skips'])}"
        )
        if st["false_skips"]:
            print(f"  FALSE: {', '.join(st['false_skips'])}")

    out_path = args.output or run_dir / OUTPUT_FILENAME
    doc = {
        "run": {
            "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "boxes_file": str(boxes_path),
            "iso_dist": args.iso_dist,
            "expand": args.expand,
            "white_min": args.white_min,
            "house_max_px": args.house_max_px,
            "qual_max_px": qual_hmax,
            "boundary_tol": args.boundary_tol,
            "ring_rgb": list(ring_rgb),
            "excluded": sorted(excluded),
        },
        "rules": rules,
        "results": {
            k: {
                "n_qualifying_frames": qual[k],
                "n_house_frames": house[k],
                "house_frame_indices": house_idx[k],
            }
            for k in order
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"results -> {out_path}")


if __name__ == "__main__":
    main()
