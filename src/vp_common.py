"""Shared helpers for the video processing pipeline scripts."""

from __future__ import annotations

import base64
import json
import re
import shutil
import subprocess
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator


# Project layout: code and prompts live in src/, source videos in media/,
# preprocessing run dirs (clips, frames, results) in runs/. All path
# references in the project go through these constants.
SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
MEDIA_DIR = PROJECT_ROOT / "media"
RUNS_DIR = PROJECT_ROOT / "runs"
PROMPTS_DIR = SRC_DIR / "prompts"
ENV_FILE = PROJECT_ROOT / ".env"

# Resolved from PATH at import time so subprocess calls use absolute paths;
# the bare name is kept as a fallback so failures still name the tool.
FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
FFPROBE = shutil.which("ffprobe") or "ffprobe"

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}


class FfmpegError(RuntimeError):
    """An ffmpeg subprocess failed (missing binary or non-zero exit)."""


ERR_FFMPEG_FRAME_EXTRACTION = (
    "frame extraction failed for {video} (exit code {code})"
)


class UnknownThinkingLevelError(ValueError):
    """A --thinking value other than on/off was requested."""

    def __init__(self, level: str) -> None:
        """Build the error message from the offending level."""
        super().__init__(f"unknown thinking level {level!r}")


def coerce_bool(v: object) -> object:
    """Coerce common string answers ("yes", "no", "true", "1", ...) to bool.

    Values that are not recognized strings are returned unchanged.
    """
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("yes", "true", "1"):
            return True
        if s in ("no", "false", "0"):
            return False
    return v


class ClipJudgment(BaseModel):
    """Strict schema for the model's per-clip answer.

    Mirrors the field rules in experiments/prompts/wheelchair_curling.md;
    validation
    failures flag formatting issues in the results file.
    """

    model_config = ConfigDict(extra="ignore")

    is_curling_throw: bool
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str
    description: str

    @field_validator("is_curling_throw", mode="before")
    @classmethod
    def _coerce_bool(cls, v: object) -> object:
        return coerce_bool(v)

    @field_validator("confidence", mode="before")
    @classmethod
    def _coerce_confidence(cls, v: object) -> object:
        if isinstance(v, str):
            try:
                v = float(v.strip().rstrip("%"))
            except ValueError:
                return v  # let pydantic report the type error
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 1.0:
            v = v / 100.0  # model answered on a 0-100 scale
        return v


class ClipJudgmentMinimal(BaseModel):
    """Verdict-only schema for image models (no confidence or reason).

    Mirrors experiments/prompts/wheelchair_curling_cosmos.md; any extra
    fields the model
    adds are ignored (they cost nothing to drop, and flagging them as errors
    would penalize a harmless habit).
    """

    model_config = ConfigDict(extra="ignore")

    is_curling_throw: bool

    @field_validator("is_curling_throw", mode="before")
    @classmethod
    def _coerce_bool(cls, v: object) -> object:
        return coerce_bool(v)


FRAME_RE = re.compile(r"^frame_\d+\.jpe?g$")

VIDEO_MIME_BY_EXT = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".mkv": "video/x-matroska",
    ".avi": "video/x-msvideo",
}


def find_videos(path: Path) -> list[Path]:
    """Collect video files under a path.

    If path is itself a video file, it is returned alone; otherwise every
    video file found recursively under the directory is returned. Hidden
    directories (e.g. a set's .preview/ cut folder) are never scanned.
    """
    path = Path(path)
    if path.is_file():
        return [path] if path.suffix.lower() in VIDEO_EXTENSIONS else []
    out: list[Path] = []
    for p in path.rglob("*"):
        rel = p.relative_to(path)
        if any(part.startswith(".") for part in rel.parts[:-1]):
            continue
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS:
            out.append(p)
    return sorted(out)


def find_frames(clip_dir: Path) -> list[Path]:
    """Find a clip folder's existing frame_*.jpg files, in temporal order."""
    return sorted(
        p for p in Path(clip_dir).iterdir() if FRAME_RE.match(p.name)
    )


def extract_frames(video: Path, fps: float, jpeg_q: int = 4) -> list[Path]:
    """Extract uniform N-fps JPEG frames from `video` into its own folder.

    Frames are written to a temp directory first and moved into place on
    success, so an ffmpeg failure never wipes out the clip's existing frames.
    A re-run at a different fps replaces the clip's frame set entirely (no
    stale leftovers). `jpeg_q` is ffmpeg's mjpeg scale: 2 (best) .. 31
    (smallest).
    """
    video = Path(video)
    tmp_dir = video.parent / ".frames_tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir()
    cmd = [
        FFMPEG,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(video),
        "-vf",
        f"fps={fps:g}",
        "-q:v",
        str(jpeg_q),
        str(tmp_dir / "frame_%04d.jpg"),
    ]
    try:
        subprocess.run(cmd, check=True, shell=False)
    except subprocess.CalledProcessError as e:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise FfmpegError(
            ERR_FFMPEG_FRAME_EXTRACTION.format(video=video, code=e.returncode)
        ) from e
    new_frames = sorted(tmp_dir.glob("frame_*.jpg"))
    for old in find_frames(video.parent):
        old.unlink()
    for f in new_frames:
        f.rename(video.parent / f.name)
    shutil.rmtree(tmp_dir)
    return find_frames(video.parent)


def subsample_frames(
    frames: list[Path], duration: float, target_fps: float
) -> list[Path]:
    """Select ~`duration * target_fps` frames evenly from a frame sequence.

    E.g. 20 frames (5s @ 4fps) with target_fps=1 -> indices 0, 4, 8, 12, 16
    (the 1st, 5th, 9th, 13th, 17th frame). Never upsamples: if the target count
    exceeds the available frames, all of them are returned.
    """
    n = len(frames)
    if n == 0 or target_fps <= 0:
        return list(frames)
    target = max(1, round(duration * target_fps))
    if target >= n:
        return list(frames)
    stride = n / target
    picked: list[Path] = []
    seen: set[int] = set()
    for i in range(target):
        idx = round(i * stride)
        if idx not in seen:
            seen.add(idx)
            picked.append(frames[idx])
    return picked


def load_env_file(path: Path) -> dict[str, str]:
    """Parse a simple KEY=VALUE .env file.

    Blank lines and # comments are ignored; values may be wrapped in optional
    single or double quotes. An absent file yields an empty dict.
    """
    values: dict[str, str] = {}
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return values
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip("'\"")
        if key:
            values[key] = value
    return values


def load_system_prompt(value: str) -> str:
    """Resolve a --system-prompt value to prompt text.

    An existing file path is read as text; anything else is used verbatim as
    the prompt itself.
    """
    p = Path(value)
    if p.is_file():
        return p.read_text(encoding="utf-8")
    return value


def picker_start_dir(
    current_text: str, *, for_file: bool, fallback: Path
) -> str:
    """Starting dir for a file/dir picker (GUI).

    Honors the field's current text when it points at an existing location
    (itself for directories, its parent for files); otherwise uses
    `fallback` (e.g. media/ for videos, runs/ for run dirs).
    """
    p = Path(current_text).expanduser() if current_text.strip() else None
    if p is not None:
        if p.is_dir():
            return str(p)
        if for_file and p.parent.is_dir():
            return str(p.parent)
    return str(fallback)


def b64_data_uri(path: Path, mime: str) -> str:
    """Build a base64 data URI for a local file (for inline API payloads)."""
    data = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return f"data:{mime};base64," + data


def probe_duration(path: Path) -> float | None:
    """Probe a media file's duration in seconds, or None if unreadable."""
    r = subprocess.run(
        [
            FFPROBE,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "csv=p=0",
            str(path),
        ],
        capture_output=True,
        text=True,
        shell=False,
        check=False,
    )
    if r.returncode != 0 or not r.stdout.strip():
        return None
    try:
        return float(r.stdout.strip())
    except ValueError:
        return None


def probe_codec(path: Path) -> str | None:
    """Probe a media file's video codec name (e.g. "av1", "h264"), or None."""
    r = subprocess.run(
        [
            FFPROBE,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name",
            "-of",
            "csv=p=0",
            str(path),
        ],
        capture_output=True,
        text=True,
        shell=False,
        check=False,
    )
    if r.returncode != 0:
        return None
    out = r.stdout.strip()
    return out.splitlines()[0].strip() if out else None


def resolve_thinking(level: str) -> tuple[dict | None, dict]:
    """Map a thinking level (on/off) to Qwen3-style request parameters.

    Only the on/off switch is sent per request; budget and effort specifics
    are configured at model load time on the server side. The return value
    is (chat_template_kwargs or None, extra_top_level_fields).
    """
    if level == "on":
        return {"enable_thinking": True}, {}
    if level == "off":
        return {"enable_thinking": False}, {}
    raise UnknownThinkingLevelError(level)


def parse_model_json(text: str | None) -> tuple[dict | None, str | None]:
    """Parse a model's JSON answer tolerantly (fences, surrounding prose)."""
    if text is None:
        return None, "empty response"
    t = text.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", t, re.DOTALL)
    if fence:
        t = fence.group(1).strip()
    try:
        obj = json.loads(t)
    except json.JSONDecodeError:
        obj = None
    if isinstance(obj, dict):
        return obj, None
    start = t.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(t)):
            ch = t[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(t[start : i + 1])
                    except json.JSONDecodeError:
                        break
                    if isinstance(obj, dict):
                        return obj, None
        start = t.find("{", start + 1)
    return None, "no JSON object found in response"


def deep_merge(
    base: dict[str, object], override: dict[str, object]
) -> dict[str, object]:
    """Recursively merge two dicts; values from override win.

    Nested dicts are merged key by key; any other value in override replaces
    the one in base.
    """
    out = dict(base)
    for k, v in override.items():
        cur = out.get(k)
        if isinstance(v, dict) and isinstance(cur, dict):
            out[k] = deep_merge(cur, v)
        else:
            out[k] = v
    return out
