#!/usr/bin/env python3
"""Contact sheet: all frames of a clip in one image (or N images).

Combines the frame_*.jpg files of a clip dir into a grid image with
each frame numbered in its top-left corner (white text with a dark
outline), on a white background with a gutter between frames — one
image to feed an LLM instead of ten. No title bar: it carries nothing
the LLM can act on. Works on condensed/ clips,
throw_windows/ windows, or original clip dirs.

When the run's cut_box_conf.json (cut_conf_test.py) scores the clip's
anchor frame, the LAST frame also gets the detector's relevant stone
boxes drawn on it (dark halo + bright green core). Boxes pass the same
two-tier confidence rule as the cut-selection gate (conf >= high-conf,
or a lone box >= single-box, from the set's manifest config), so the
LLM can locate the stone even when ice paint or logo graphics hide it
while scoreboard/background false positives stay off the sheet.

With --sheets N the frames are split into N images saved under a
<n>_sheet/ (or <n>_sheets/) subdir inside the clip dir instead of the
top-level sheet.jpg — e.g. --sheets 2 gives 2_sheets/sheet_1.jpg +
sheet_2.jpg with 5 frames each; --sheets 1 gives 1_sheet/sheet_1.jpg
with all 10.

Examples:
  python clip_sheet.py runs/<run_dir>/condensed/c_003
  python clip_sheet.py --all runs/<run_dir>/condensed
  python clip_sheet.py --all runs/<run_dir>/cut_clips --sheets 2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


CELL_W = 384
COLS = 5
GAP = 8  # white gutter between frames (and around the grid)
CONF_FILENAME = "cut_box_conf.json"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI flags for clip_sheet.py."""
    parser = argparse.ArgumentParser(
        description=(
            "Contact sheet(s) for a clip dir (one image by default; "
            "--sheets N splits the frames into N images)"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(__doc__ or "").split("Examples:", 1)[-1],
    )
    parser.add_argument(
        "clip_dirs",
        nargs="*",
        type=Path,
        help="clip dir(s) containing frame_*.jpg",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="sheet every c_*/win_* sub-dir of the first positional dir "
        "(e.g. a condensed/ or throw_windows/ dir)",
    )
    parser.add_argument(
        "--sheets",
        type=int,
        default=0,
        metavar="N",
        help=(
            "split the frames into N sheet images saved under a "
            "<n>_sheet/ (or <n>_sheets/) subdir inside each clip dir, "
            "removing the top-level sheet.jpg (default 0: single "
            "sheet.jpg as before; e.g. 2 -> 5 frames per image)"
        ),
    )
    return parser.parse_args(argv)


def build_canvas(imgs: list, first_frame: int = 1) -> np.ndarray:
    """Compose the grid image for one sheet.

    White background with a GAP gutter around every frame; each frame is
    numbered in its top-left corner (white text with a dark outline). No
    title bar — it carries nothing the LLM can act on.
    """
    cell_h = max(i.shape[0] for i in imgs)
    rows = (len(imgs) + COLS - 1) // COLS
    canvas_w = COLS * CELL_W + (COLS + 1) * GAP
    grid_h = rows * cell_h + (rows + 1) * GAP
    body = np.full((grid_h, canvas_w, 3), 255, dtype="uint8")
    for idx, img in enumerate(imgs):
        r, cidx = divmod(idx, COLS)
        y = GAP + r * (cell_h + GAP)
        x = GAP + cidx * (CELL_W + GAP)
        body[y : y + img.shape[0], x : x + CELL_W] = img
        num = str(first_frame + idx)
        pos = (x + 6, y + 28)
        cv2.putText(
            body,
            num,
            pos,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            body,
            num,
            pos,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return body


def split_groups(n_items: int, n_parts: int) -> list[tuple[int, int]]:
    """(lo, hi) index ranges splitting n_items into n_parts groups."""
    base, extra = divmod(n_items, n_parts)
    out: list[tuple[int, int]] = []
    lo = 0
    for g in range(n_parts):
        size = base + (1 if g < extra else 0)
        out.append((lo, lo + size))
        lo += size
    return out


def find_conf_file(clip_dir: Path) -> Path | None:
    """Locate the run's cut_box_conf.json, walking up from the clip dir.

    Frame-set clips live at <run>/<set>/<clip> and original clips at
    <run>/<clip>; cut_conf_test.py writes the confidence records at the
    run root either way. Returns None when the run has no such file.
    """
    for parent in (clip_dir.parent, clip_dir.parent.parent):
        candidate = parent / CONF_FILENAME
        if candidate.is_file():
            return candidate
    return None


def _anchor_frame(manifest: dict | None, clip_name: str) -> int | None:
    """The clip's last-frame global index, per its manifest window."""
    if not manifest:
        return None
    for w in manifest.get("windows", []):
        key = w.get("clip") or w.get("window")
        if key != clip_name:
            continue
        anchor = w.get("anchor_global_frame")
        if anchor is not None:
            return int(anchor)
        src = w.get("source_frames") or []
        return int(src[-1]) if src else None
    return None


def gated_stone_boxes(
    boxes: list, hi: float, single: float | None
) -> list[list[float]]:
    """cut_clips' two-tier relevance rule on [conf, x0, y0, x1, y1] boxes.

    Boxes at conf >= hi are relevant; otherwise a LONE box at
    conf >= single counts (scoreboard hallucinations come as clusters, so
    a lone mid-confidence box is usually a real stone). Mirrors
    cut_clips.effective_count. Returns xyxy lists for the kept boxes.
    """
    valid = [
        b
        for b in boxes
        if isinstance(b, list)
        and len(b) == 5
        and all(isinstance(v, (int, float)) for v in b)
    ]
    hi_boxes = [b for b in valid if float(b[0]) >= hi]
    if hi_boxes:
        return [list(b[1:]) for b in hi_boxes]
    if single is not None and len(valid) == 1 and float(valid[0][0]) >= single:
        return [list(valid[0][1:])]
    return []


def gated_boxes_for_last_frame(
    conf_doc: dict, clip_dir: Path, manifest: dict | None
) -> list[list[float]]:
    """Gated stone boxes (source-pixel xyxy) for the clip's LAST frame.

    A cut-set clip's last frame is the cut frame its window is anchored
    on, and cut_box_conf.json scores exactly those frames — so the
    overlay reuses the same boxes AND confidences the clip-selection
    gate used, under the thresholds recorded in the set's manifest
    config (fallback 0.85 high / 0.70 lone). Returns [] when the clip
    has no anchor or its anchor was never scored.
    """
    anchor = _anchor_frame(manifest, clip_dir.name)
    if anchor is None:
        return []
    cuts = conf_doc.get("cuts")
    if not isinstance(cuts, list):
        return []
    cfg = (manifest or {}).get("config") or {}
    hi = float(cfg.get("high_conf") or 0.85)
    single_cfg = cfg.get("single_box", 0.70)
    single = float(single_cfg) if single_cfg is not None else None
    for rec in cuts:
        if not isinstance(rec, dict) or rec.get("frame") != anchor:
            continue
        boxes = rec.get("boxes")
        if not isinstance(boxes, list):
            return []
        return gated_stone_boxes(boxes, hi, single)
    return []


def draw_stone_boxes(img: np.ndarray, boxes: list, scale: float) -> None:
    """Overlay detector stone boxes on a sheet cell.

    Boxes are in source-pixel coordinates; scale converts them to the cell
    image. Each box gets a dark halo under a bright green core so it stays
    visible on bright ice paint as well as dark surfaces.
    """
    for box in boxes:
        if not isinstance(box, list) or len(box) != 4:
            continue
        try:
            x0, y0, x1, y1 = (float(v) * scale for v in box)
        except (TypeError, ValueError):
            continue
        if x1 <= x0 or y1 <= y0:
            continue
        p0 = (round(x0), round(y0))
        p1 = (round(x1), round(y1))
        cv2.rectangle(img, p0, p1, (0, 0, 0), 4)
        cv2.rectangle(img, p0, p1, (0, 255, 0), 2)


def make_sheet(clip_dir: Path, n_sheets: int = 0) -> list[Path]:
    """Build sheet image(s) for a clip dir.

    n_sheets < 1: the legacy single <clip_dir>/sheet.jpg with all frames.
    n_sheets >= 1: split the frames into n_sheets images saved under
    <clip_dir>/<n>_sheet|sheets/; an existing top-level sheet.jpg is
    removed so the subdir is the only output.
    """
    frames = sorted(clip_dir.glob("frame_*.jpg"))
    if not frames:
        print(f"skip {clip_dir}: no frame_*.jpg")
        return []
    imgs = []
    orig_ws: list[int] = []
    for p in frames:
        img = cv2.imread(str(p))
        if img is None:
            print(f"warning: cannot read {p}")
            continue
        orig_ws.append(img.shape[1])
        scale = CELL_W / img.shape[1]
        imgs.append(
            cv2.resize(
                img,
                (CELL_W, int(img.shape[0] * scale)),
                interpolation=cv2.INTER_AREA,
            )
        )
    if not imgs:
        return []

    manifest = None
    man_path = clip_dir.parent / "manifest.json"
    if man_path.is_file():
        try:
            manifest = json.loads(man_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            manifest = None

    # Annotate the LAST frame with the detector's RELEVANT stone boxes so
    # the model can locate the stone even when ice paint or logo graphics
    # hide it; the two-tier conf rule (same as the cut-selection gate)
    # keeps scoreboard/background false positives off the sheet.
    conf_path = find_conf_file(clip_dir)
    if conf_path is not None:
        try:
            conf_doc = json.loads(conf_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            conf_doc = {}
        boxes = gated_boxes_for_last_frame(conf_doc, clip_dir, manifest)
        if boxes:
            draw_stone_boxes(imgs[-1], boxes, CELL_W / orig_ws[-1])

    if n_sheets < 1:
        body = build_canvas(imgs)
        out = clip_dir / "sheet.jpg"
        cv2.imwrite(str(out), body, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"{out} ({body.shape[1]}x{body.shape[0]})")
        return [out]

    n = min(n_sheets, len(imgs))
    sub = clip_dir / ("1_sheet" if n == 1 else f"{n}_sheets")
    sub.mkdir(exist_ok=True)
    old = clip_dir / "sheet.jpg"
    if old.is_file():
        old.unlink()
    outs: list[Path] = []
    for g, (lo, hi) in enumerate(split_groups(len(imgs), n), 1):
        body = build_canvas(imgs[lo:hi], lo + 1)
        out = sub / f"sheet_{g}.jpg"
        cv2.imwrite(str(out), body, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"{out} ({body.shape[1]}x{body.shape[0]})")
        outs.append(out)
    return outs


def main() -> None:
    """Build contact sheets for the given clip dir(s)."""
    args = parse_args()
    dirs = [d.resolve() for d in args.clip_dirs]
    if args.all:
        if not dirs:
            msg = "error: --all needs the parent dir as its first argument"
            raise SystemExit(msg)
        parent = dirs.pop(0)
        subdirs = [d for pat in ("c_*", "win_*") for d in parent.glob(pat)]
        dirs += sorted(d for d in subdirs if d.is_dir())
    if not dirs:
        msg = "error: give clip dir(s), or --all <parent> [more dirs]"
        raise SystemExit(msg)
    for d in dirs:
        make_sheet(d, args.sheets)


if __name__ == "__main__":
    main()
