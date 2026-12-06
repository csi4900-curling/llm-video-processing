#!/usr/bin/env python3
"""Split a video into clips, or extract uniform-fps JPEG frames from clips.

Two modes (auto-detected from the first argument):

  1. SPLIT — argument is a video file. Creates a new unique run directory under
     runs/ (or --output-dir) and stores the video as 5-second clips:

         runs/<stem>_<YYYYmmdd_HHMMSS>/clip_000/clip_000.mp4
         runs/<stem>_<YYYYmmdd_HHMMSS>/clip_001/clip_001.mp4
         ...

     Cuts are frame-accurate (per-clip libx264 re-encode) and audio is
     dropped; a final partial clip is kept if the video length is not a
     multiple of the clip length.

  2. FRAMES — argument is a directory (e.g. a run dir from mode 1) plus --fps.
     Extracts uniform N-fps JPEG frames from every clip found in it, stored
     next to the clip video as frame_0001.jpg, frame_0002.jpg, ...
     Existing frame_*.jpg files for a clip are replaced on re-run.

Examples:
  python preprocess_video.py /path/to/game.mp4
  python preprocess_video.py /path/to/game.mp4 --clip-length 10
  python preprocess_video.py runs/game_20261007_150300 --fps 4
"""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from vp_common import (
    FFMPEG,
    RUNS_DIR,
    extract_frames,
    find_videos,
    probe_duration,
)


if TYPE_CHECKING:
    from collections.abc import Callable


DEFAULT_OUTPUT_ROOT = RUNS_DIR

# A final partial clip shorter than this is a rounding artifact (e.g. a single
# frame past the last full segment) and is dropped.
MIN_TAIL_SECONDS = 1.0


def unique_run_dir(output_root: Path, stem: str) -> Path:
    """Create a fresh, non-colliding run dir name under output_root.

    The base name is <stem>_<YYYYmmdd_HHMMSS> (UTC); if it already exists,
    _1, _2, ... suffixes are appended until the path is free.
    """
    base = f"{stem}_{datetime.now(UTC):%Y%m%d_%H%M%S}"
    run_dir = output_root / base
    i = 1
    while run_dir.exists():
        run_dir = output_root / f"{base}_{i}"
        i += 1
    return run_dir


def split_video(
    video: Path,
    clip_length: float,
    output_root: Path,
    progress: Callable[[int, int], None] | None = None,
) -> tuple[Path, list[Path]]:
    """Split `video` into clips under a fresh run dir.

    `progress(current, total)` is called before each clip is encoded (1-based);
    pass None for the plain CLI behaviour.
    """
    duration = probe_duration(video)
    if duration is None or duration <= 0:
        sys.exit(f"error: could not read the duration of {video}")
    n_clips = max(1, math.ceil(duration / clip_length - 1e-6))
    tail = duration - (n_clips - 1) * clip_length
    if n_clips > 1 and tail < MIN_TAIL_SECONDS:
        n_clips -= 1  # drop sub-MIN_TAIL_SECONDS tail artifact

    run_dir = unique_run_dir(output_root, video.stem)
    run_dir.mkdir(parents=True)

    clips: list[Path] = []
    for i in range(n_clips):
        if progress is not None:
            progress(i + 1, n_clips)
        # Input-side -ss with re-encoding is frame-accurate and decodes only
        # the needed window; each clip's timestamps start at 0.
        flat = run_dir / f"clip_{i:03d}.mp4"
        cmd = [
            FFMPEG,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{i * clip_length:g}",
            "-t",
            f"{clip_length:g}",
            "-i",
            str(video),
            "-an",  # drop audio: not needed for vision, smaller payloads
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            str(flat),
        ]
        subprocess.run(cmd, check=True, shell=False)
        d = run_dir / f"clip_{i:03d}"
        d.mkdir()
        flat.rename(d / flat.name)
        clips.append(d / flat.name)
    return run_dir, clips


def main() -> None:
    """CLI entry point: split mode (video arg) or frame mode (dir + --fps)."""
    ap = argparse.ArgumentParser(
        description=(
            "Split a video into 5-second clips, or extract uniform-fps frames "
            "from a clip directory."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(__doc__ or "").split("Examples:", 1)[-1],
    )
    ap.add_argument(
        "path",
        help="video file (split mode) or directory of clips (frame mode)",
    )
    ap.add_argument(
        "--fps",
        type=float,
        default=None,
        help="frame mode only: uniform frames per second to extract (e.g. 4)",
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="root under which new run dirs are created "
        f"(default: {DEFAULT_OUTPUT_ROOT})",
    )
    ap.add_argument(
        "--clip-length",
        type=float,
        default=5.0,
        help="seconds per clip (default 5)",
    )
    ap.add_argument(
        "--jpeg-q",
        type=int,
        default=4,
        help="mjpeg quality for frames, 2 (best) .. 31 (smallest), default 4",
    )
    args = ap.parse_args()

    path = Path(args.path)
    if not path.exists():
        sys.exit(f"error: {path} does not exist")

    if path.is_file():
        if args.fps is not None:
            ap.error("--fps only applies to frame mode (pass a directory)")
        print(f"splitting {path.name} into {args.clip_length:g}s clips ...")
        run_dir, clips = split_video(
            path, args.clip_length, Path(args.output_dir)
        )
        print(f"run dir: {run_dir}")
        for c in clips:
            d = probe_duration(c)
            if d is not None:
                print(f"  {c.parent.name}  {d:.2f}s")
            else:
                print(f"  {c.parent.name}")
        print(f"\n{len(clips)} clips written.")
        print(
            f"Extract frames with:\n  python {Path(sys.argv[0]).name} "
            f"{run_dir} --fps 4"
        )
    elif path.is_dir():
        if args.fps is None:
            ap.error("frame mode requires --fps (e.g. --fps 4)")
        videos = find_videos(path)
        if not videos:
            sys.exit(f"error: no video files found under {path}")
        failed: list[tuple[Path, str]] = []
        for v in videos:
            try:
                frames = extract_frames(v, args.fps, args.jpeg_q)
            except (OSError, RuntimeError) as e:
                failed.append((v, str(e)))  # keep going; report at the end
                print(f"{v.parent.name}: FAILED — {e}")
                continue
            print(f"{v.parent.name}: {len(frames)} frames @ {args.fps:g} fps")
        if failed:
            first = failed[0][0].parent.name
            sys.exit(
                f"error: {len(failed)}/{len(videos)} clips failed frame "
                f"extraction (first: {first})"
            )
    else:
        sys.exit(f"error: {path} is neither a file nor a directory")


if __name__ == "__main__":
    main()
