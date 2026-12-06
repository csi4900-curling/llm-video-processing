#!/usr/bin/env python3
"""Probe the house ring color from aerial views (initial pass).

Broadcasts differ in house design: Beijing 2022 painted its outer ring
a bright blue that the default RGB window of sheet_check.py /
throw_windows.py was tuned for, but Milano Cortina 2026 uses a darker
blue AND paints the arena boards/background the same hue family — no
RGB window can separate ring from boards there (measured: a window
tuned to the ring flags ~20% of open-ice throw-candidate frames).

This pass finds top-down ("aerial") views of the house — geometrically
unique regardless of color: a saturated outer annulus around white ice
around a saturated inner circle (sheet_check.house_aerial) — extracts
the outer ring color, derives an RGB window from it, and VALIDATES that
window before trusting it:

1. AERIAL SCAN — every frame with >= 1 YOLO box is tested with
   house_aerial (score 3 = all three concentric bands as expected).
2. DERIVE — the per-frame median BGR of the outer band, pooled across
   aerial frames, yields a cross-frame spread; the window is that
   spread plus small margins (RGB: RMAX,GMIN,GMAX,BMIN).
3. VALIDATE — every frame that passes the stage-1 lone-stone + white
   annulus checks (i.e. an open-ice throw candidate) is counted under
   the derived window, full and narrow center band. A config is SAFE
   when it kills <= 5% of open-ice candidates while marking >= half of
   the aerial frames as house-visible.

Output <run_dir>/ring_colors.json (consumed by throw_windows.py):
  mode "rgb"        — a safe validated window; use ring_rgb + band.
  mode "structural" — no safe RGB window, but enough aerial views:
                      throw_windows marks a frame house-visible when
                      house_aerial fires on it (color-agnostic) OR the
                      derived anchor_window px count exceeds its stage
                      threshold (catches prominent houses cut off by
                      the frame edge, which house_aerial cannot see).
  mode "none"       — too few aerial views; keep the default window.

Runs offline on <run_dir>/frame_boxes.json + frames — no GPU. Takes a
few minutes for a full match (two passes over stone-bearing frames).

Examples:
  python ring_probe.py runs/<run_dir>
  python ring_probe.py runs/<run_dir> --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypedDict

import cv2
import numpy as np


# experiments sit outside src/; make the pipeline modules importable.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sheet_check import annulus_white, house_aerial, house_px_count


OUTPUT_FILENAME = "ring_colors.json"

# Stage-1 parameters used for the validation pass (throw_windows
# defaults): a candidate frame has a lone box with white annulus.
ISO_DIST = 200.0
EXPAND = 1.6
GATE_WHITE_MIN = 0.7
KILL_PX = 15000  # stage-1 --qual-max-px default


def clip_num(key: str) -> int:
    """Numeric suffix of a clip key ('clip_042' -> 42)."""
    return int(key.rsplit("_", 1)[1])


def lone_white_frame(img: np.ndarray, xyxy: list[list[float]]) -> bool:
    """Stage-1 checks 1+2 only (lone box + white annulus), no house."""
    if not xyxy:
        return False
    cents = [((x[0] + x[2]) / 2.0, (x[1] + x[3]) / 2.0) for x in xyxy]
    best_white = 0.0
    for i, (cx, cy) in enumerate(cents):
        if any(
            np.hypot(cx - ox, cy - oy) < ISO_DIST
            for j, (ox, oy) in enumerate(cents)
            if j != i
        ):
            continue
        best_white = max(best_white, annulus_white(img, xyxy[i], EXPAND))
    return best_white >= GATE_WHITE_MIN


def derive_window(outer_bgr: np.ndarray) -> tuple[int, int, int, int]:
    """RGB window [RMAX,GMIN,GMAX,BMIN] from pooled outer-band medians.

    outer_bgr: (N, 3) array of per-frame median BGR of the ring band.
    Margins mirror how the Beijing default relates to its ring color.
    """
    r = outer_bgr[:, 2].astype(float)
    g = outer_bgr[:, 1].astype(float)
    b = outer_bgr[:, 0].astype(float)
    bounds = (
        int(np.percentile(r, 98)) + 20,
        int(np.percentile(g, 2)) - 20,
        int(np.percentile(g, 98)) + 20,
        int(np.percentile(b, 2)) - 15,
    )
    rmax, gmin, gmax, bmin = (max(0, min(255, v)) for v in bounds)
    return (rmax, gmin, gmax, bmin)


BAND_VARIANTS = ((0.25, 0.75), (0.35, 0.65))


class _BandStats(TypedDict):
    false_kills: int
    aerial_marked: int


class ValidationResult(TypedDict):
    """Kill stats of a derived window over throw-candidate frames."""

    candidate_frames: int
    aerial_cands: int
    variants: dict[str, _BandStats]


def validate_window(
    run_dir: Path,
    all_boxes: dict[str, list[list[list[float]]]],
    window: tuple[int, int, int, int],
    aerial: set[tuple[str, int]],
) -> ValidationResult:
    """Kill stats of a window over open-ice throw-candidate frames.

    A candidate frame is one passing the stage-1 lone-stone + white
    annulus checks. 'false_kills' = candidates NOT in an aerial view
    that the window would flag house-visible; 'aerial_marked' = aerial
    candidates it does flag (the desired behavior).
    """
    cands = 0
    aerial_cands = 0
    per_band: dict[str, _BandStats] = {
        f"{lo}-{hi}": _BandStats(false_kills=0, aerial_marked=0)
        for lo, hi in BAND_VARIANTS
    }
    for ck in sorted(all_boxes, key=clip_num):
        for f, xyxy in enumerate(all_boxes[ck], 1):
            if not any(xyxy):
                continue
            img = cv2.imread(str(run_dir / ck / f"frame_{f:04d}.jpg"))
            if img is None or not lone_white_frame(img, xyxy):
                continue
            cands += 1
            is_aerial = (ck, f) in aerial
            if is_aerial:
                aerial_cands += 1
            for x_lo, x_hi in BAND_VARIANTS:
                hp = house_px_count(img, window, x_lo, x_hi)
                if hp <= KILL_PX:
                    continue
                key = f"{x_lo}-{x_hi}"
                if is_aerial:
                    per_band[key]["aerial_marked"] += 1
                else:
                    per_band[key]["false_kills"] += 1
    return {
        "candidate_frames": cands,
        "aerial_cands": aerial_cands,
        "variants": per_band,
    }


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the ring probe."""
    parser = argparse.ArgumentParser(
        description="Probe the house ring color from aerial views.",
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
        "--min-aerial",
        type=int,
        default=10,
        help=(
            "minimum aerial house frames for a usable result "
            "(default 10; fewer -> mode 'none')"
        ),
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
        help="list resolved settings; do not load images",
    )
    return parser.parse_args()


def main() -> None:
    """Scan for aerial views, derive + validate a window, write JSON."""
    args = parse_args()
    run_dir = Path(args.run_dir).expanduser()
    boxes_path = args.boxes or run_dir / "frame_boxes.json"
    if not boxes_path.is_file():
        sys.exit(
            f"error: {boxes_path} not found — "
            "run stone_motion.py --save-boxes first"
        )
    all_boxes = json.loads(boxes_path.read_text(encoding="utf-8"))
    order = sorted(all_boxes, key=clip_num)
    print(f"{len(order)} clips | min_aerial={args.min_aerial}")
    if args.dry_run:
        print("dry run — no images loaded")
        return

    # --- pass 1: aerial house views ----------------------------------
    hits: list[dict[str, Any]] = []
    n_scanned = 0
    for i, ck in enumerate(order, 1):
        for f, _xyxy in enumerate(all_boxes[ck], 1):
            if not any(all_boxes[ck][f - 1]):
                continue
            img = cv2.imread(str(run_dir / ck / f"frame_{f:04d}.jpg"))
            if img is None:
                continue
            n_scanned += 1
            res = house_aerial(img)
            if res is not None:
                hits.append({"clip": ck, "frame": f, **res})
        print(f"[{i}/{len(order)}] {ck} ({len(hits)} aerial so far)")
    aerial = {(h["clip"], h["frame"]) for h in hits}
    print(f"{n_scanned} stone frames scanned | {len(hits)} aerial views")

    doc: dict[str, object] = {
        "generated_by": "ring_probe.py",
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "boxes_file": str(boxes_path),
        "n_frames_scanned": n_scanned,
        "n_aerial_frames": len(hits),
        "aerial_examples": [f"{h['clip']} f{h['frame']}" for h in hits[:12]],
    }

    if len(hits) < args.min_aerial:
        doc.update(
            ring_bgr_median=None,
            derived_window_rgb=None,
            mode="none",
            ring_rgb=None,
            band=None,
            validation=None,
            note=(
                f"fewer than {args.min_aerial} aerial house views — "
                "keep the default ring window"
            ),
        )
        _write(doc, args)
        return

    # --- derive window from pooled outer-band medians ----------------
    outer = np.array(
        [h["bands"]["outer"]["med_bgr"] for h in hits], dtype=float
    )
    mid = np.array([h["bands"]["mid"]["med_bgr"] for h in hits])
    inner = np.array([h["bands"]["inner"]["med_bgr"] for h in hits])
    window = derive_window(outer)
    doc.update(
        ring_bgr_median=[int(v) for v in np.median(outer, axis=0)],
        mid_band_bgr_median=[int(v) for v in np.median(mid, axis=0)],
        inner_band_bgr_median=[int(v) for v in np.median(inner, axis=0)],
        derived_window_rgb=window,
    )

    # --- validate: which band variant (if any) is safe ---------------
    print(
        f"derived window RGB R<{window[0]}, {window[1]}<G<{window[2]},"
        f" B>{window[3]} — validating on open-ice candidates..."
    )
    stats = validate_window(
        run_dir,
        all_boxes,
        window,
        aerial,  # type: ignore[arg-type]
    )
    cands = stats["candidate_frames"]
    aer_cands = stats["aerial_cands"]
    variants = stats["variants"]
    doc["validation"] = {
        "window": window,
        "kill_px": KILL_PX,
        "candidate_frames": cands,
        "aerial_cands": aer_cands,
        "variants": variants,
    }

    def safe(key: str) -> bool:
        v = variants[key]
        return cands == 0 or (
            v["false_kills"] <= 0.05 * cands
            and v["aerial_marked"] >= max(4, 0.5 * aer_cands)
        )

    best: str | None = None
    for key in ("0.25-0.75", "0.35-0.65"):
        if safe(key) and (
            best is None
            or variants[key]["false_kills"] < variants[best]["false_kills"]
        ):
            best = key
    if best is not None:
        x_lo, x_hi = (float(p) for p in best.split("-"))
        doc.update(mode="rgb", ring_rgb=window, band=[x_lo, x_hi])
    else:
        # No safe window for the stage-1 gate, but the derived window
        # still separates a PROMINENT house (cut off by the frame edge,
        # invisible to house_aerial) from clean open ice — throw_windows
        # uses it as the partial-house px gate at its own thresholds.
        gate_band = min(
            (f"{lo}-{hi}" for lo, hi in BAND_VARIANTS),
            key=lambda k: variants[k]["false_kills"],
        )
        g_lo, g_hi = (float(p) for p in gate_band.split("-"))
        doc.update(
            mode="structural",
            ring_rgb=None,
            band=None,
            anchor_window=window,
            anchor_band=[g_lo, g_hi],
            note=(
                "no RGB window separates the ring from boards here — "
                "throw_windows marks a frame house-visible when an "
                "aerial house structure is detected on it OR the "
                "anchor_window px count exceeds its stage threshold"
            ),
        )
    _write(doc, args)


def _write(doc: dict[str, object], args: argparse.Namespace) -> None:
    out_path = args.output or Path(args.run_dir).expanduser() / OUTPUT_FILENAME
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    mode = doc["mode"]
    if mode == "rgb":
        rgb = doc["ring_rgb"]
        if isinstance(rgb, list) and len(rgb) == 4:
            print(
                f"mode=rgb | ring BGR {doc['ring_bgr_median']} | "
                f"window R<{rgb[0]}, {rgb[1]}<G<{rgb[2]}, B>{rgb[3]}"
            )
        else:
            print("mode=rgb | (missing window)")
    elif mode == "structural":
        aw = doc.get("anchor_window")
        ab = doc.get("anchor_band")
        if (
            isinstance(aw, list)
            and len(aw) == 4
            and isinstance(ab, list)
            and len(ab) == 2
        ):
            print(
                "mode=structural | no safe RGB window (boards share the "
                f"ring hue) — aerial detection + px gate "
                f"(R<{aw[0]}, {aw[1]}<G<{aw[2]}, B>{aw[3]}, band "
                f"{ab[0]:.2f}-{ab[1]:.2f}) will be used"
            )
        else:
            print(
                "mode=structural | no safe RGB window (boards share the "
                "ring hue) — structural aerial detection will be used"
            )
    else:
        print("mode=none | not enough aerial views — default kept")
    print(f"results -> {out_path}")


if __name__ == "__main__":
    main()
