#!/usr/bin/env python3
"""Annotated frames where the high-conf cut-gate variants disagree.

Reads <run>/cut_box_conf.json (written by cut_conf_test.py) and, for every
camera-cut frame whose keep/reject decision differs between the gate
variants (>= 1 stone box with conf >= --high-conf, capped at max 1 / 2 /
3 / unlimited), saves the frame with ALL its YOLO boxes drawn:

  - high-confidence boxes (conf >= --high-conf) in GREEN
  - everything else (e.g. ~0.78 scoreboard detections) in RED
  - each box labeled with its confidence; a header bar shows the cut
    time and which variants keep it

Output is bucketed by the number of high-confidence boxes, so you can
browse exactly what each cap would add:

  <out>/hc2/      exactly 2 high-conf boxes (kept from "max 2" up)
  <out>/hc3/      exactly 3 high-conf boxes (kept from "max 3" up)
  <out>/hc4plus/  4 or more high-conf boxes (kept by "unlimited" only)

Cuts with 0 or 1 high-conf box are identical under every variant and are
not saved. With --base-conf B (higher than --high-conf T) the script
instead saves the BORDERLINE cuts — those with at least one box in
[T, B): the frames whose gate membership changes when the threshold
drops from B to T. The header then shows the high-conf count at BOTH
thresholds, so you can see whether a borderline box is a real second
stone or noise (e.g. deciding between 0.85 and 0.84). With
--single-box CONF it saves cuts with EXACTLY ONE box whose conf is in
[CONF, --high-conf): the frames a two-tier gate (lone stone may be
lower-confidence, e.g. 0.70, while multi-box cuts still need 0.85)
would newly keep — scoreboard hallucinations come as clusters, so a
lone mid-confidence box is usually a real stone at an awkward angle.

No GPU needed — the boxes come from the saved JSON.

Examples:
  python cut_conf_frames.py runs/<run_dir>
  python cut_conf_frames.py runs/<run_dir> --high-conf 0.84 \
      --base-conf 0.85 --output-dir runs/<run_dir>/cut_conf_frames/t0.84
  python cut_conf_frames.py runs/<run_dir> --single-box 0.70 \
      --output-dir runs/<run_dir>/cut_conf_frames/single0.70
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2


# experiments sit outside src/; make the pipeline modules importable.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cut_stone_probe import load_boxes
from throw_windows import clip_num


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI flags for cut_conf_frames.py."""
    parser = argparse.ArgumentParser(
        description=(
            "Save annotated frames where the high-conf gate variants disagree."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(__doc__ or "").split("Examples:", 1)[-1],
    )
    parser.add_argument(
        "run_dir", help="preprocessing run dir (frames + cut_box_conf.json)"
    )
    parser.add_argument(
        "--high-conf",
        type=float,
        default=None,
        help=(
            "confidence that counts as a real stone (default: the value "
            "saved in cut_box_conf.json, else 0.85)"
        ),
    )
    parser.add_argument(
        "--base-conf",
        type=float,
        default=None,
        metavar="CONF",
        help=(
            "borderline mode: save cuts with at least one box in "
            "[--high-conf, CONF) — the frames whose gate membership "
            "changes when the threshold drops from CONF to --high-conf; "
            "the header shows the high-conf count at both thresholds"
        ),
    )
    parser.add_argument(
        "--single-box",
        type=float,
        default=None,
        metavar="CONF",
        help=(
            "two-tier gate mode: save cuts with EXACTLY ONE box whose "
            "conf is in [CONF, --high-conf) — the frames a relaxed "
            "single-stone threshold (e.g. 0.70 while multi-box cuts "
            "still need 0.85) would newly keep"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        metavar="DIR",
        help=("annotated-frame output dir (default <run>/cut_conf_frames)"),
    )
    return parser.parse_args(argv)


def kept_by_variants(hc: int) -> list[str]:
    """Which of the four gate variants keep a cut with `hc` high-conf boxes."""
    out: list[str] = []
    for label, cap in (
        ("max 1", 1),
        ("max 2", 2),
        ("max 3", 3),
        ("unlimited", 0),
    ):
        if hc >= 1 and (cap == 0 or hc <= cap):
            out.append(label)
    return out


def main() -> None:
    """Save annotated frames for the cuts where variants disagree."""
    args = parse_args()
    run_dir = Path(args.run_dir).resolve()
    conf_path = run_dir / "cut_box_conf.json"
    if not conf_path.is_file():
        msg = f"error: {conf_path} not found — run cut_conf_test.py first"
        raise SystemExit(msg)
    doc = json.loads(conf_path.read_text(encoding="utf-8"))
    cfg = doc.get("config") or {}
    high_conf = (
        args.high_conf
        if args.high_conf is not None
        else float(cfg.get("high_conf", 0.85))
    )
    if args.base_conf is not None and args.base_conf <= high_conf:
        msg = "error: --base-conf must be higher than --high-conf"
        raise SystemExit(msg)
    if args.single_box is not None and args.single_box >= high_conf:
        msg = "error: --single-box must be lower than --high-conf"
        raise SystemExit(msg)
    if args.base_conf is not None and args.single_box is not None:
        msg = "error: use --base-conf OR --single-box, not both"
        raise SystemExit(msg)

    boxes, fps = load_boxes(run_dir)
    by_num = {clip_num(k): k for k in boxes}
    out_dir = args.output_dir or run_dir / "cut_conf_frames"
    out_dir.mkdir(parents=True, exist_ok=True)
    # clear stale buckets from an earlier (possibly different-threshold) run
    for pattern in ("hc*", "single_box"):
        for old in out_dir.glob(pattern):
            if old.is_dir():
                for f in old.iterdir():
                    f.unlink()
                old.rmdir()

    counts: dict[str, int] = {}
    missing = 0
    for row in doc["cuts"]:
        t, a = float(row["t"]), int(row["frame"])
        boxes_in = [list(b) for b in row["boxes"]]
        hc = sum(1 for b in boxes_in if b[0] >= high_conf)
        hc_base = (
            sum(1 for b in boxes_in if b[0] >= args.base_conf)
            if args.base_conf is not None
            else 0
        )
        if args.single_box is not None:
            if len(boxes_in) != 1 or not (
                args.single_box <= boxes_in[0][0] < high_conf
            ):
                continue  # not a lone box in [CONF, high-conf)
        elif args.base_conf is not None:
            if hc == hc_base:
                continue  # no box in the borderline band [T, B)
        elif hc < 2:
            continue  # identical decision under every variant
        key = by_num.get((a - 1) // (10 * fps))
        if key is None:
            missing += 1
            continue
        f = (a - 1) % (10 * fps) + 1
        src = run_dir / key / f"frame_{f:04d}.jpg"
        img = cv2.imread(str(src))
        if img is None:
            missing += 1
            continue

        for conf, x1, y1, x2, y2 in boxes_in:
            color = (0, 255, 0) if conf >= high_conf else (0, 0, 255)
            p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
            cv2.rectangle(img, p1, p2, color, 2)
            text = f"{conf:.2f}"
            ty = max(0, p1[1] - 6)
            cv2.putText(
                img,
                text,
                (p1[0], ty),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                3,
                cv2.LINE_AA,
            )
            cv2.putText(
                img,
                text,
                (p1[0], ty),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                1,
                cv2.LINE_AA,
            )

        if args.single_box is not None:
            header = (
                f"t={t:8.2f}s  frame {a}  |  single box: "
                f"{boxes_in[0][0]:.3f} (two-tier gate >= "
                f"{args.single_box:g})"
            )
        else:
            extra = (
                f" | at {args.base_conf:g}: {hc_base}"
                if args.base_conf is not None
                else ""
            )
            header = (
                f"t={t:8.2f}s  frame {a}  |  high-conf boxes: {hc}"
                f"{extra}  |  kept by: "
                f"{', '.join(kept_by_variants(hc))}"
            )
        bar_h = 36
        canvas = cv2.copyMakeBorder(
            img, bar_h, 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0)
        )
        cv2.putText(
            canvas,
            header,
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        bucket = (
            "single_box"
            if args.single_box is not None
            else (f"hc{hc}" if hc <= 3 else "hc4plus")
        )
        bdir = out_dir / bucket
        bdir.mkdir(parents=True, exist_ok=True)
        dest = bdir / f"t{t:09.2f}_a{a}.jpg"
        cv2.imwrite(str(dest), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])
        counts[bucket] = counts.get(bucket, 0) + 1

    if missing:
        print(f"warning: {missing} cuts without a readable frame — skipped")
    total = sum(counts.values())
    if args.single_box is not None:
        band = f"single box in [{args.single_box:g}, {high_conf:g})"
    elif args.base_conf is not None:
        band = f"borderline band [{high_conf:g}, {args.base_conf:g})"
    else:
        band = f"high-conf >= {high_conf:g}"
    print(f"{total} frames saved ({band}) -> {out_dir}")
    for bucket in sorted(counts):
        print(f"  {bucket:<8}: {counts[bucket]:4d}")


if __name__ == "__main__":
    main()
