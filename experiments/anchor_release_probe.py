#!/usr/bin/env python3
"""Release-moment probe for condensed anchors (beta near-dup resolver).

Companion to cond_anchor_conf.py (stone confidences): runs a PERSON
detector (yolov8n, COCO class 0) plus the stone model on the three
frames around each condensed anchor that passes the same two-tier
anchor rule as cut_clips.py --merge-condensed:

    release visible = some frame in {a-1s, a, a+1s} has BOTH
      - a central person box (conf >= 0.5, center inside the central
        region, area >= 1% of the frame), and
      - at least one stone box (conf >= 0.3).

A release moment shows the thrower together with the stone on/near
the stick; mid-glide anchors show a lone stone (or only peripheral
people — officials at the boards, reaction close-ups — which the
central-box filter rejects). cut_clips.py --release-probe uses this
signal to resolve near-duplicate condensed/cut pairs: release visible
keeps the condensed clip and drops the nearby cut(s); otherwise the
condensed clip is dropped.

Offline; CPU by default (the 3090s run the user's llama.cpp server).
Output <run>/cond_anchor_release.json is keyed by anchor global frame,
so it stays valid across clip-recipe changes.

Examples:
  python anchor_release_probe.py runs/<run_dir>
  python anchor_release_probe.py runs/<run_dir> --device cuda
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path


# experiments sit outside src/; make the pipeline modules importable.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cut_clips import anchor_kept
from cut_stone_probe import load_boxes
from stone_filter import DEFAULT_WEIGHTS, pin_cuda_gpu
from throw_windows import clip_num


# ultralytics ships no usable type info; match cosmos.py's pragmas
# pyright: reportExplicitAny=false
# pyright: reportAny=false
# pyright: reportUnknownVariableType=false
# pyright: reportUnknownMemberType=false
# pyright: reportUnknownArgumentType=false

PERSON_CLASS = 0  # COCO "person"
PERSON_CONF = 0.5  # person box floor
STONE_CONF = 0.3  # stone box floor (co-occurrence test only)
REGION_X = (0.15, 0.85)  # central band: on-ice players, not frame edges
REGION_Y = (0.08, 0.92)
MIN_AREA = 0.01  # >= 1% of the frame (rejects heads / fragments)
FRAME_OFFSETS = (-1, 0, 1)  # seconds around the anchor


@dataclass
class AnchorRelease:
    """Probed release visibility for one condensed anchor."""

    clip: str
    t: float
    release_visible: bool = False
    offset_s: int = 0
    person_conf: float = 0.0
    n_stones: int = 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI flags for anchor_release_probe.py."""
    parser = argparse.ArgumentParser(
        description=(
            "Probe condensed anchors for a visible release moment "
            "(central person + stone in one frame)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(__doc__ or "").split("Examples:", 1)[-1],
    )
    parser.add_argument(
        "run_dir",
        help="preprocessing run dir (frames + condensed/manifest.json)",
    )
    parser.add_argument(
        "--high-conf",
        type=float,
        default=0.85,
        metavar="CONF",
        help=(
            "anchor rule: keep anchors with >= 1 stone box at this "
            "confidence (default 0.85 — must match the cut_clips.py "
            "merge build)"
        ),
    )
    parser.add_argument(
        "--single-box",
        type=float,
        default=0.70,
        metavar="CONF",
        help=(
            "anchor rule: a LONE box counts at this lower confidence "
            "(default 0.70 — must match the cut_clips.py merge build)"
        ),
    )
    parser.add_argument(
        "--person-model",
        type=Path,
        default=Path(__file__).resolve().parent / "yolov8n.pt",
        metavar="FILE",
        help=(
            "COCO YOLO weights for person detection (default "
            "yolov8n.pt — downloaded once by ultralytics)"
        ),
    )
    parser.add_argument(
        "--stone-model",
        type=Path,
        default=DEFAULT_WEIGHTS,
        metavar="FILE",
        help=f"stone YOLO weights (default {DEFAULT_WEIGHTS})",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="cpu",
        help=(
            "inference device; the 3090s are busy with llama.cpp so "
            "the default is cpu (default cpu)"
        ),
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=32,
        help=(
            "frames per predict() call — ultralytics loads a whole "
            "list of image paths into ONE batch, so the list is "
            "chunked manually (default 32)"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        metavar="FILE",
        help=("output JSON (default <run_dir>/cond_anchor_release.json)"),
    )
    return parser.parse_args(argv)


def central_person(pred: object, w: int, h: int) -> tuple[float, bool] | None:
    """Best central person box in one prediction, if any.

    Returns (conf, passes_central_filter); None when the frame has no
    person-class boxes at all.
    """
    b = getattr(pred, "boxes", None)  # pyright: ignore[reportAttributeAccessIssue]
    if b is None or len(b) == 0:
        return None
    best: tuple[float, bool] | None = None
    for i in range(len(b)):
        if int(b.cls[i]) != PERSON_CLASS:  # pyright: ignore[reportArgumentType]
            continue
        conf = float(b.conf[i])  # pyright: ignore[reportArgumentType]
        if conf < PERSON_CONF:
            continue
        x1, y1, x2, y2 = (float(v) for v in b.xyxy[i])  # pyright: ignore[reportArgumentType]
        cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
        area = (x2 - x1) * (y2 - y1) / (w * h)
        central = (
            REGION_X[0] <= cx <= REGION_X[1]
            and REGION_Y[0] <= cy <= REGION_Y[1]
            and area >= MIN_AREA
        )
        if best is None or conf > best[0]:
            best = (conf, central)
    return best


def n_stones(pred: object) -> int:
    """Number of stone boxes in one prediction."""
    b = getattr(pred, "boxes", None)  # pyright: ignore[reportAttributeAccessIssue]
    if b is None:
        return 0
    return len(b)


def main() -> None:
    """Probe every rule-passing condensed anchor and save the results."""
    args = parse_args()
    pin_cuda_gpu()
    run_dir = Path(args.run_dir).resolve()
    boxes, fps = load_boxes(run_dir)
    by_num = {clip_num(k): k for k in boxes}
    a_max = max(clip_num(k) * 10 * fps + len(v) for k, v in boxes.items())

    man_path = run_dir / "condensed" / "manifest.json"
    conf_path = run_dir / "cond_anchor_conf.json"
    if not man_path.is_file() or not conf_path.is_file():
        msg = (
            f"error: needs {man_path} and {conf_path} — run "
            "condensed.py and cond_anchor_conf.py first"
        )
        raise SystemExit(msg)
    man = json.loads(man_path.read_text(encoding="utf-8"))
    cdoc = json.loads(conf_path.read_text(encoding="utf-8"))
    aconf: dict[int, list[list[float]]] = {
        int(c["frame"]): [[float(v) for v in b] for b in c["boxes"]]
        for c in cdoc["clips"]
    }

    items: list[tuple[int, str, float, int, Path]] = []
    n_rule_dropped = 0
    skipped = 0
    for w in man["windows"]:
        a = int(w["anchor_global_frame"])
        blist = aconf.get(a)
        if blist is None:
            continue  # anchor unreadable at scoring time
        if not anchor_kept(blist, args.high_conf, args.single_box):
            n_rule_dropped += 1
            continue
        for off in FRAME_OFFSETS:
            h = a + off * fps
            key = (
                by_num.get((h - 1) // (10 * fps)) if 1 <= h <= a_max else None
            )
            if key is None:
                skipped += 1
                continue
            cf = (h - 1) % (10 * fps) + 1
            src = run_dir / key / f"frame_{cf:04d}.jpg"
            if not src.is_file():
                skipped += 1
                continue
            items.append((a, w["clip"], (a - 1) / fps, off, src))
    if skipped:
        print(f"warning: {skipped} frames outside the dense grid")

    try:
        from ultralytics import YOLO  # noqa: PLC0415
    except ImportError as e:
        msg = (
            f"error: ultralytics is not installed ({e}) — "
            "install with: uv pip install ultralytics"
        )
        raise SystemExit(msg) from e
    for name, model in (
        ("person", args.person_model),
        ("stone", args.stone_model),
    ):
        if not model.is_file():
            msg = f"error: {name} weights not found: {model}"
            raise SystemExit(msg)

    device = args.device
    if device == "auto":
        import torch  # noqa: PLC0415

        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(
        f"{len(items)} frames ({len({a for a, *_ in items})} anchors) "
        f"| person {args.person_model.name} + stone "
        f"{args.stone_model.name} on {device} (batch {args.batch})"
    )

    t0 = time.monotonic()
    person_model = YOLO(str(args.person_model))
    stone_model = YOLO(str(args.stone_model))

    # Chunk manually: this ultralytics version routes a list of image
    # paths through LoadPilAndNumpy, which loads the ENTIRE list into one
    # batch and ignores batch= (hundreds of frames -> OOM).
    p_preds: list[object] = []
    for i in range(0, len(items), args.batch):
        chunk = [src for *_rest, src in items[i : i + args.batch]]
        p_preds.extend(
            person_model.predict(
                chunk, conf=PERSON_CONF, device=device, verbose=False
            )
        )

    s_preds: list[object] = []
    for i in range(0, len(items), args.batch):
        chunk = [src for *_rest, src in items[i : i + args.batch]]
        s_preds.extend(
            stone_model.predict(
                chunk, conf=STONE_CONF, device=device, verbose=False
            )
        )

    anchors: dict[int, AnchorRelease] = {}
    for (a, clip, t, off, _src), pp, sp in zip(
        items, p_preds, s_preds, strict=True
    ):
        entry = anchors.get(a)
        if entry is None:
            entry = AnchorRelease(clip, t)
            anchors[a] = entry
        person = central_person(pp, 1920, 1080)
        n_st = n_stones(sp)
        if (
            not entry.release_visible
            and person is not None
            and person[1]
            and n_st >= 1
        ):
            entry.release_visible = True
            entry.offset_s = off
            entry.person_conf = round(person[0], 3)
            entry.n_stones = n_st

    out_path = args.output or run_dir / "cond_anchor_release.json"
    out_path.write_text(
        json.dumps(
            {
                "config": {
                    "fps": fps,
                    "high_conf": args.high_conf,
                    "single_box": args.single_box,
                    "person_model": str(args.person_model),
                    "stone_model": str(args.stone_model),
                    "person_conf": PERSON_CONF,
                    "stone_conf": STONE_CONF,
                    "region_x": list(REGION_X),
                    "region_y": list(REGION_Y),
                    "min_area": MIN_AREA,
                    "n_anchors": len(anchors),
                },
                "anchors": {
                    str(a): asdict(v) for a, v in sorted(anchors.items())
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    elapsed = round(time.monotonic() - t0, 1)
    visible = [v for v in anchors.values() if v.release_visible]
    print(
        f"\n{len(anchors)} anchors probed "
        f"({n_rule_dropped} dropped by the anchor rule) "
        f"| elapsed {elapsed}s"
    )
    print(f"release visible: {len(visible)}/{len(anchors)}")
    for v in sorted(visible, key=lambda e: e.t):
        print(
            f"  {v.clip} t={v.t:.1f}s (offset {v.offset_s:+d}s, "
            f"person {v.person_conf:.2f}, stones {v.n_stones})"
        )
    print(f"results -> {out_path}")


if __name__ == "__main__":
    main()
