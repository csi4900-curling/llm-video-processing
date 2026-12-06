#!/usr/bin/env python3
"""Clips from stone-showing camera cuts — cut-based throw candidates.

Experiment step 2 (user, 2026-11-14): after every throw the broadcast
cuts to a shot showing the stone; keep every detected camera cut whose
new shot passes the stone gate and take the 9 frames before it. The
gate counts YOLO stone boxes in the first frame of the new shot: the
default is EXACTLY ONE (the validated baseline); --max-stones 0
relaxes it to ANY number of stones, so cuts whose new shot also shows
background stones qualify too. Each kept cut becomes a clip: frame 10
= the cut frame (first frame of the new shot), frames 1-9 = the 9 s
before it (1 s spacing, same LLM input format as condensed/).

All qualifying cuts are kept — no label-based filtering — so the
output is a superset of throws: replays and other stone shots show up
as extra clips. When labels.json exists, the report scores recall
(labeled throws with a clip anchored within [start, +44 s]) and
precision (clips whose 10 s window overlaps a labeled clip).

High-confidence gate (2026-11-18): the detector counts the broadcast
scoreboard as stones on some footage (~0.78 conf vs ~0.90 for true
top-view stones). With --high-conf N the gate instead counts only
boxes with conf >= N (read from <probe dir>/cut_box_conf.json, written
by cut_conf_test.py); --min-stones/--max-stones then apply to that
count and the output defaults to <run_dir>/cut_clips_hc<max>.

Two-tier gate: --single-box S relaxes the LONE-box case — a cut whose
new shot has exactly one box is kept when its conf >= S even though S
is below --high-conf (scoreboard hallucinations come as clusters, so a
lone mid-confidence box is usually a real stone at an awkward angle);
multi-box cuts still need the high-conf rule.

Condensed merge: --merge-condensed unions in the motion-detected
anchors from condensed/manifest.json whose anchor frame passes the
same confidence rule (>= 1 box >= --high-conf, or a lone box >=
--single-box; NO cap — top views legitimately show several stones),
using <run>/cond_anchor_conf.json. Each manifest window records its
source ("cut", "condensed" or "both"). Merged condensed clips use a
shifted recipe: the anchor is frame 3 (2 s before + 7 s after) so a
missed throw shows release plus glide, while a late (mid-glide)
anchor becomes pure glide and self-rejects; cut-sourced clips still
end at the anchor.

Near-duplicate resolution (beta): --release-probe FILE reads
cond_anchor_release.json (from anchor_release_probe.py). For each
condensed clip with a cut/both clip within --near-window seconds,
the probe decides which side shows the release: visible keeps the
condensed clip and drops the cut(s); not visible keeps the cut(s)
and drops the condensed clip. Condensed clips without a nearby cut
are always kept. Runs after the merge, before the overlap pass.

The default final sets are scenedetect-only (no --merge-condensed):
simple and proven; the merged + release-probe build is a beta
variant for recovering no-camera-change throws.

Overlap post-pass: --drop-overlap-earlier walks the kept clips in time
order and deletes clip n-1 whenever it shares any source frame with
clip n (two cuts within ~9 s on the same sub-second phase), keeping
the later anchor. Runs after the condensed merge, so cross-source
overlaps are covered too.

Scene detection runs once per video (~3 min); pass --probe to reuse a
cut_stone_probe.py result instead of re-decoding the video. Existing
c_* dirs and manifest.json in the output dir are removed first, so
reruns rebuild deterministically. This does not touch clips/ or
condensed/.

Examples:
  python cut_clips.py runs/<run_dir> --video media/<match>.mkv
  python cut_clips.py runs/<run_dir> --probe runs/<run_dir>/cut_probe.json
  python cut_clips.py runs/<run_dir> --probe runs/<run_dir>/cut_probe.json \
      --high-conf 0.85 --max-stones 2
  # default final recipe (scenedetect-only, two-tier gate + dedup):
  python cut_clips.py runs/<run_dir> --probe runs/<run_dir>/cut_probe.json \
      --high-conf 0.85 --single-box 0.70 --max-stones 2 \
      --drop-overlap-earlier --output-dir runs/<run_dir>/cut_clips_final
  # beta: + condensed merge with release-probe near-dup resolution:
  python cut_clips.py runs/<run_dir> --probe runs/<run_dir>/cut_probe.json \
      --high-conf 0.85 --single-box 0.70 --max-stones 2 \
      --merge-condensed \
      --release-probe runs/<run_dir>/cond_anchor_release.json \
      --drop-overlap-earlier \
      --output-dir runs/<run_dir>/cut_clips_merged_beta
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from cut_stone_probe import box_counts, detect_cuts, load_boxes
from stone_filter import read_labels
from throw_windows import clip_num


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI flags for cut_clips.py."""
    parser = argparse.ArgumentParser(
        description="Build clips from one-stone camera cuts.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(__doc__ or "").split("Examples:", 1)[-1],
    )
    parser.add_argument(
        "run_dir", help="preprocessing run dir (frames + frame_boxes.json)"
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        metavar="FILE",
        help="full source video (required unless --probe is given)",
    )
    parser.add_argument(
        "--probe",
        type=Path,
        default=None,
        metavar="FILE",
        help=(
            "reuse a cut_stone_probe.py result (cut_probe.json) "
            "instead of re-detecting scenes"
        ),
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
            "video decode backend for fresh scene detection (default "
            "opencv; use pyav for AV1 webm files that OpenCV cannot "
            "decode)"
        ),
    )
    parser.add_argument(
        "--min-stones",
        type=int,
        default=1,
        help=(
            "keep cuts whose new shot has at least this many stone "
            "boxes (default 1)"
        ),
    )
    parser.add_argument(
        "--max-stones",
        type=int,
        default=1,
        help=(
            "keep cuts with at most this many stone boxes; 0 = "
            "unlimited (default 1: exactly one stone — the validated "
            "baseline; use 0 for any number of stones)"
        ),
    )
    parser.add_argument(
        "--high-conf",
        type=float,
        default=None,
        metavar="CONF",
        help=(
            "gate on boxes with conf >= CONF instead of all boxes "
            "(needs --probe plus <probe dir>/cut_box_conf.json from "
            "cut_conf_test.py); the min/max-stones limits then apply "
            "to the high-confidence count"
        ),
    )
    parser.add_argument(
        "--single-box",
        type=float,
        default=None,
        metavar="CONF",
        help=(
            "two-tier gate: a cut with EXACTLY ONE box is kept when "
            "its conf >= CONF even below --high-conf (e.g. 0.70 while "
            "multi-box cuts still need 0.85); needs the same "
            "cut_box_conf.json as --high-conf"
        ),
    )
    parser.add_argument(
        "--merge-condensed",
        action="store_true",
        help=(
            "union in condensed.py anchors whose anchor frame passes "
            "the confidence rule (>= 1 box >= --high-conf, or a lone "
            "box >= --single-box; no cap); needs condensed/manifest."
            "json plus cond_anchor_conf.json from cond_anchor_conf.py"
        ),
    )
    parser.add_argument(
        "--drop-overlap-earlier",
        action="store_true",
        help=(
            "post-pass over the kept clips in time order: when clip n "
            "shares any source frame with clip n-1, delete clip n-1 "
            "(keep the later anchor)"
        ),
    )
    parser.add_argument(
        "--release-probe",
        type=Path,
        default=None,
        metavar="FILE",
        help=(
            "near-duplicate resolution (beta): cond_anchor_release."
            "json from anchor_release_probe.py — for each condensed "
            "clip with a cut/both clip within --near-window, keep the "
            "side whose probe says the release is visible"
        ),
    )
    parser.add_argument(
        "--near-window",
        type=float,
        default=9.0,
        metavar="SECONDS",
        help=(
            "--release-probe pair-matching window in seconds (default "
            "9.0 = one clip span)"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        metavar="DIR",
        help="clip output dir (default <run_dir>/cut_clips)",
    )
    return parser.parse_args(argv)


def passes_gate(n: int, args: argparse.Namespace) -> bool:
    """Does a new shot with n stone boxes pass the keep gate?"""
    return n >= args.min_stones and (
        args.max_stones == 0 or n <= args.max_stones
    )


def conf_lists(probe: Path) -> dict[int, list[float]]:
    """Cut frame -> YOLO box confidences (every box above the floor).

    Reads <probe dir>/cut_box_conf.json (written by cut_conf_test.py).
    """
    conf_path = probe.parent / "cut_box_conf.json"
    if not conf_path.is_file():
        msg = (
            f"error: --high-conf/--single-box needs {conf_path} — run "
            "cut_conf_test.py first"
        )
        raise SystemExit(msg)
    doc = json.loads(conf_path.read_text(encoding="utf-8"))
    return {
        int(r["frame"]): [float(b[0]) for b in r["boxes"]] for r in doc["cuts"]
    }


def effective_count(
    clist: list[float], hi: float, single_box: float | None
) -> int:
    """Gate count for one cut frame under the two-tier rule.

    High-conf boxes (conf >= hi) each count 1; otherwise a LONE box at
    conf >= single_box counts as 1 stone; anything else is 0.
    """
    hc = sum(1 for c in clist if c >= hi)
    if hc >= 1:
        return hc
    if single_box is not None and len(clist) == 1 and clist[0] >= single_box:
        return 1
    return 0


def kept_cuts(
    args: argparse.Namespace,
    boxes: dict[str, list],
    fps: int,
    by_num: dict[int, str],
    a_max: int,
) -> list[tuple[float, int]]:
    """(cut time s, absolute anchor frame) for every kept cut."""
    if args.probe is not None:
        doc = json.loads(args.probe.read_text(encoding="utf-8"))
        cfg = doc.get("config") or {}
        if cfg.get("fps") != fps:
            msg = (
                f"error: probe was made at {cfg.get('fps')} fps but "
                f"this run is {fps} fps — rerun cut_stone_probe.py"
            )
            raise SystemExit(msg)
        clists = (
            conf_lists(args.probe)
            if args.high_conf is not None or args.single_box is not None
            else None
        )
        hi = args.high_conf if args.high_conf is not None else 0.85
        kept: list[tuple[float, int]] = []
        for r in doc["cuts"]:
            a = int(r["frame"])
            if clists is None:
                n = int(r["boxes"][0])
            else:
                # cuts whose frame was unreadable at scoring time score 0
                n = effective_count(clists.get(a) or [], hi, args.single_box)
            if passes_gate(n, args):
                kept.append((float(r["t"]), a))
        return kept
    if args.high_conf is not None or args.single_box is not None:
        msg = (
            "error: --high-conf/--single-box needs --probe — "
            "confidences come from cut_box_conf.json, which scores "
            "saved probe cuts"
        )
        raise SystemExit(msg)
    video = args.video
    if video is None:
        msg = "error: give --video or --probe"
        raise SystemExit(msg)
    cuts = detect_cuts(video, args)
    print(
        f"{len(cuts)} cuts (threshold={args.threshold}, "
        f"min_scene_len={args.min_scene_len})"
    )
    out: list[tuple[float, int]] = []
    for tc in cuts:
        a = round(tc * fps) + 1
        if not 1 <= a <= a_max:
            continue
        counts = box_counts(by_num, boxes, a, fps, 5)
        if counts and passes_gate(counts[0], args):
            out.append((tc, a))
    return out


def anchor_kept(
    blist: list[list[float]], hi: float, single_box: float | None
) -> bool:
    """Anchor rule: >= 1 box at high conf, or a lone box at --single-box.

    No max-stones cap on purpose — condensed anchors are motion-
    validated top views where several real stones are normal (the cap
    is a scoreboard defense for cut frames, not for these).
    """
    if any(b[0] >= hi for b in blist):
        return True
    return (
        single_box is not None
        and len(blist) == 1
        and blist[0][0] >= single_box
    )


def merge_condensed(
    args: argparse.Namespace,
    run_dir: Path,
    fps: int,
    final: list[tuple[float, int]],
    sources: dict[int, str],
) -> None:
    """Union condensed anchors passing the anchor rule into `final`."""
    man_path = run_dir / "condensed" / "manifest.json"
    conf_path = run_dir / "cond_anchor_conf.json"
    if not man_path.is_file() or not conf_path.is_file():
        msg = (
            f"error: --merge-condensed needs {man_path} and "
            f"{conf_path} — run condensed.py and cond_anchor_conf.py "
            "first"
        )
        raise SystemExit(msg)
    man = json.loads(man_path.read_text(encoding="utf-8"))
    cdoc = json.loads(conf_path.read_text(encoding="utf-8"))
    aconf: dict[int, list[list[float]]] = {
        int(c["frame"]): [[float(v) for v in b] for b in c["boxes"]]
        for c in cdoc["clips"]
    }
    hi = args.high_conf if args.high_conf is not None else 0.85
    existing = {a for _t, a in final}
    new_items: list[tuple[float, int]] = []
    dropped_rule = 0
    for w in man["windows"]:
        a = int(w["anchor_global_frame"])
        blist = aconf.get(a)
        if blist is None:
            continue  # anchor frame unreadable at scoring time
        if not anchor_kept(blist, hi, args.single_box):
            dropped_rule += 1
            continue
        if a in existing:
            sources[a] = "both"
        else:
            new_items.append(((a - 1) / fps, a))
            sources[a] = "condensed"
    if new_items:
        merged = sorted(final + new_items, key=lambda x: x[1])
        final.clear()
        final.extend(merged)
    print(
        f"merge-condensed: +{len(new_items)} condensed anchors "
        f"(anchor rule dropped {dropped_rule})"
    )


def resolve_near_duplicates(
    args: argparse.Namespace,
    fps: int,
    final: list[tuple[float, int]],
    sources: dict[int, str],
) -> None:
    """Drop one side of each condensed/cut near-duplicate pair (beta).

    For every condensed-source anchor with a probe entry and at least
    one non-condensed anchor within --near-window: a visible release
    keeps the condensed clip and drops the cut(s); otherwise the
    condensed clip is dropped. Condensed clips without a nearby cut
    are always kept (gap fillers; late anchors self-reject as glide).
    """
    if args.release_probe is None:
        return
    doc = json.loads(args.release_probe.read_text(encoding="utf-8"))
    rel = {int(k): v for k, v in (doc.get("anchors") or {}).items()}
    w = round(args.near_window * fps)
    drop_cuts: set[int] = set()
    drop_conds: set[int] = set()
    for _tc, a in final:
        if sources.get(a) != "condensed":
            continue
        info = rel.get(a)
        if info is None:
            continue  # unprobed anchor: leave the pair alone
        nearby = [
            b
            for _t2, b in final
            if sources.get(b) != "condensed" and abs(b - a) <= w
        ]
        if not nearby:
            continue
        if info.get("release_visible"):
            drop_cuts.update(nearby)
        else:
            drop_conds.add(a)
    drop = drop_cuts | drop_conds
    if drop:
        final[:] = [(t, a) for t, a in final if a not in drop]
        print(
            f"release-dedup: dropped {len(drop_conds)} condensed + "
            f"{len(drop_cuts)} cut clips (window "
            f"{args.near_window:g} s)"
        )


def main(argv: list[str] | None = None) -> None:
    """Detect one-stone cuts, build clips, score against labels."""
    args = parse_args(argv)
    run_dir = Path(args.run_dir).resolve()
    boxes, fps = load_boxes(run_dir)
    by_num = {clip_num(k): k for k in boxes}
    a_max = max(clip_num(k) * 10 * fps + len(v) for k, v in boxes.items())

    def clip_frames(a: int, *, condensed: bool) -> list[int]:
        """The 10 s-spaced source frames for one anchor.

        Cut clips end at the anchor (the cut frame). Condensed clips put
        the anchor at frame 3 — 2 s before plus 7 s after — so a missed
        throw shows release plus glide, while a late (mid-glide) anchor
        becomes pure glide and self-rejects.
        """
        if condensed:
            hs = [a - fps * k for k in (2, 1, 0)] + [
                a + fps * k for k in range(1, 8)
            ]
        else:
            hs = [a - fps * (9 - k) for k in range(10)]
        return [h for h in hs if 1 <= h <= a_max]

    anchors = kept_cuts(args, boxes, fps, by_num, a_max)
    seen: set[int] = set()
    final: list[tuple[float, int]] = []
    sources: dict[int, str] = {}
    for tc, a in anchors:
        if a not in seen:  # two cuts on one grid frame = same clip
            seen.add(a)
            final.append((tc, a))
            sources[a] = "cut"

    if args.merge_condensed:
        merge_condensed(args, run_dir, fps, final, sources)

    resolve_near_duplicates(args, fps, final, sources)

    if args.drop_overlap_earlier:

        def frames_of(a: int) -> set[int]:
            return set(clip_frames(a, condensed=sources.get(a) == "condensed"))

        deduped: list[tuple[float, int]] = []
        for tc, a in final:
            s = frames_of(a)
            if deduped and s & frames_of(deduped[-1][1]):
                deduped[-1] = (tc, a)  # drop the earlier clip
            else:
                deduped.append((tc, a))
        dropped = len(final) - len(deduped)
        if dropped:
            print(
                f"overlap pass: dropped {dropped} earlier clips "
                f"(shared a frame with the next clip)"
            )
        final = deduped
    gate = (
        f"stones {args.min_stones}+"
        if args.max_stones == 0
        else f"stones {args.min_stones}-{args.max_stones}"
    )
    if args.high_conf is not None or args.single_box is not None:
        hi = args.high_conf if args.high_conf is not None else 0.85
        gate += f" with conf >= {hi:g}"
        if args.single_box is not None:
            gate += f", lone box >= {args.single_box:g}"
    print(f"cuts with {gate} -> {len(final)} clips")

    if args.output_dir is not None:
        out_dir = args.output_dir
    elif args.high_conf is not None or args.single_box is not None:
        cap = "any" if args.max_stones == 0 else str(args.max_stones)
        name = f"cut_clips_hc{cap}"
        if args.merge_condensed:
            name += "_merged"
        out_dir = run_dir / name
    else:
        out_dir = run_dir / "cut_clips"
    if out_dir.exists():
        for d in sorted(out_dir.glob("c_*")):
            shutil.rmtree(d)
        old_man = out_dir / "manifest.json"
        if old_man.is_file():
            old_man.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)

    labels = read_labels(run_dir)
    windows: list[dict[str, object]] = []
    times: list[float] = []
    covered_all: set[str] = set()
    n_hit = 0
    for i, (tc, a) in enumerate(final, 1):
        key = by_num[(a - 1) // (10 * fps)]
        src = clip_frames(a, condensed=sources.get(a) == "condensed")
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
        lo, hi = src[0], src[-1]
        covered = []
        for c in sorted(labels, key=clip_num):
            if not labels[c]:
                continue
            clo = clip_num(c) * 10 * fps + 1
            chi = clo + 10 * fps - 1
            if max(lo, clo) <= min(hi, chi):
                covered.append(c)
        if covered:
            n_hit += 1
        covered_all.update(covered)
        windows.append(
            {
                "clip": f"c_{i:03d}",
                "from_clip": key,
                "cut_time_s": round(tc, 3),
                "anchor_global_frame": a,
                "source": sources.get(a, "cut"),
                "source_frames": src,
                "labeled_clips_covered": covered,
            }
        )
        times.append(round(tc, 3))

    manifest = {
        "config": {
            "fps": fps,
            "threshold": args.threshold,
            "min_scene_len": args.min_scene_len,
            "min_stones": args.min_stones,
            "max_stones": args.max_stones,
            "high_conf": args.high_conf,
            "single_box": args.single_box,
            "merge_condensed": args.merge_condensed,
            "release_probe": (
                str(args.release_probe) if args.release_probe else None
            ),
            "near_window": args.near_window,
            "drop_overlap_earlier": args.drop_overlap_earlier,
            "probe": str(args.probe) if args.probe else None,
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

    n_cond = sum(1 for w in windows if w["source"] != "cut")
    tail = f" ({n_cond} from condensed)" if n_cond else ""
    print(f"\n{len(windows)} clips{tail} -> {out_dir}")
    if labels:
        trues = [c for c in labels if labels[c]]
        starts = {c: clip_num(c) * 10 for c in trues}
        miss = sorted(set(trues) - covered_all, key=clip_num)
        n_cov = len(covered_all & set(trues))
        tail = f" | uncovered: {', '.join(miss)}" if miss else ""
        print(f"labels covered (overlap): {n_cov}/{len(trues)}{tail}")
        assigned = sum(
            1
            for c in trues
            if any(starts[c] <= t <= starts[c] + 44 for t in times)
        )
        print(
            f"labels with a clip anchor within [start, +44 s]: "
            f"{assigned}/{len(trues)}"
        )
        n_unhit = len(windows) - n_hit
        print(
            f"clips covering >= 1 label: {n_hit}/{len(windows)} "
            f"({n_unhit} cover none)"
        )
        for c in trues:
            s = starts[c]
            names = [
                w["clip"]
                for w, t in zip(windows, times, strict=True)
                if s <= t <= s + 50
            ]
            if len(names) > 1:
                print("  " + c + ": " + ", ".join(str(n) for n in names))
        orphans = [
            w["clip"]
            for w, t in zip(windows, times, strict=True)
            if not any(s <= t <= s + 50 for s in starts.values())
        ]
        print(f"orphan clips (>50 s after any throw): {len(orphans)}")
        for n in orphans:
            print("  " + str(n))


if __name__ == "__main__":
    main()
