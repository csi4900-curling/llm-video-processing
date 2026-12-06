#!/usr/bin/env python3
"""GUI preview cuts for frame-only sets (playback only, not model input).

Each window in <set>/manifest.json maps a c_NNN clip to an interval of
the source video (its source_frames on the dense grid: start = first
sampled frame's time, one sample period past the last). This script cuts
that interval out with ffmpeg (-c copy — no re-encode) into
<set>/.preview/<clip>.mp4. The .preview dir is hidden, so find_videos() and
the CLI clip scanners never treat previews as clips, and the LLM input
(frames / contact sheet) is untouched: these files exist purely for the
GUI's per-clip playback.

The cut starts at the keyframe at or before the window start (input seek +
stream copy), so a preview may begin a fraction of a second early; it always
covers essentially the whole window. Existing previews are skipped unless
--force is given; stale previews (clips dropped by a set rebuild) are
removed.

Examples:
  python preview_clips.py runs/<run_dir> --video media/<match>.mkv
  python preview_clips.py runs/<run_dir>          # video from run_info.json
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI flags for preview_clips.py."""
    parser = argparse.ArgumentParser(
        description="Build GUI preview cuts from a clip set's manifest.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(__doc__ or "").split("Examples:", 1)[-1],
    )
    parser.add_argument(
        "run_dir", help="preprocessing run dir (folder of clip_NNN/)"
    )
    parser.add_argument(
        "--set",
        default="cut_clips_final",
        metavar="NAME",
        help="clip set name under the run dir (default cut_clips_final)",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        metavar="FILE",
        help=(
            "source video (default: source_video from the run's run_info.json)"
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="rebuild previews that already exist",
    )
    return parser.parse_args(argv)


def resolve_video(args: argparse.Namespace, run_dir: Path) -> Path:
    """The source video: --video flag, else the run's run_info.json."""
    if args.video is not None:
        video = args.video
    else:
        try:
            info = json.loads(
                (run_dir / "run_info.json").read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError):
            info = {}
        src = info.get("source_video") if isinstance(info, dict) else None
        if not isinstance(src, str) or not Path(src).is_file():
            msg = (
                "error: no --video given and run_info.json has no usable "
                "source_video"
            )
            raise SystemExit(msg)
        video = Path(src)
    if not video.is_file():
        msg = f"error: not a file: {video}"
        raise SystemExit(msg)
    return video


def cut_cmd(
    ffmpeg: str, video: Path, t0: float, dur: float, out: Path, *, audio: bool
) -> list[str]:
    """One preview-cut invocation (input seek + stream copy)."""
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{t0:.3f}",
        "-i",
        str(video),
        "-t",
        f"{dur:.3f}",
        "-map",
        "0:v:0",
    ]
    if audio:
        cmd += ["-map", "0:a?"]
    return [*cmd, "-c", "copy", str(out)]


def main(argv: list[str] | None = None) -> None:
    """Cut every manifest window out of the source video."""
    args = parse_args(argv)
    run_dir = Path(args.run_dir).resolve()
    set_dir = run_dir / args.set
    man_path = set_dir / "manifest.json"
    if not man_path.is_file():
        msg = f"error: no manifest at {man_path}"
        raise SystemExit(msg)
    doc = json.loads(man_path.read_text(encoding="utf-8"))
    fps = (doc.get("config") or {}).get("fps")
    windows = doc.get("windows") or []
    if not isinstance(fps, int) or fps <= 0:
        msg = f"error: {man_path} has no usable config.fps"
        raise SystemExit(msg)
    video = resolve_video(args, run_dir)

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        print("warning: ffmpeg not found on PATH — skipping preview clips")
        return

    prev_dir = set_dir / ".preview"
    prev_dir.mkdir(exist_ok=True)
    known = {w.get("clip") for w in windows if isinstance(w, dict)}
    for old in prev_dir.glob("*.mp4"):
        if old.stem not in known:
            old.unlink()  # stale preview from a clip a rebuild dropped

    built = skipped = failed = 0
    n = len(windows)
    for i, w in enumerate(windows, 1):
        key = str(w.get("clip")) if isinstance(w, dict) else f"window {i}"
        src = w.get("source_frames") if isinstance(w, dict) else None
        out = prev_dir / f"{key}.mp4"
        if not (isinstance(src, list) and src):
            print(f"warning: {key} has no source_frames — skipped")
            failed += 1
        elif out.is_file() and not args.force:
            skipped += 1
        else:
            t0 = (src[0] - 1) / fps
            dur = (src[-1] - src[0]) / fps + 1 / fps
            try:
                subprocess.run(
                    cut_cmd(ffmpeg, video, t0, dur, out, audio=True),
                    check=True,
                    shell=False,
                )
            except subprocess.CalledProcessError:
                # the audio stream may not fit an mp4 container — retry silent
                try:
                    subprocess.run(
                        cut_cmd(ffmpeg, video, t0, dur, out, audio=False),
                        check=True,
                        shell=False,
                    )
                except subprocess.CalledProcessError:
                    print(f"warning: preview cut failed for {key}")
                    failed += 1
            else:
                built += 1
        print(
            f"[{i}/{n}] preview clips (built {built}, skipped {skipped})",
            end="\r",
        )
    print()
    print(
        f"preview clips: {built} built, {skipped} skipped, "
        f"{failed} failed -> {prev_dir}"
    )


if __name__ == "__main__":
    main()
