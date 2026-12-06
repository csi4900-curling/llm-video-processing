#!/usr/bin/env python3
"""Classify wheelchair-curling throws via an LLM endpoint.

Given a clip file, a flat directory of clips, or a preprocessing run dir
(searched recursively), asks the model whether each clip contains a
wheelchair-curling throw. Requests are independent and run concurrently.
Results are written to a per-run JSON file with full run metadata (model,
endpoint, thinking settings, temperature, fps, ...).

Two backends (--backend):
  openai (default)  an OpenAI-compatible /chat/completions endpoint — the
                    local inference server (default http://127.0.0.1:8888/v1)
  gemini            Google AI Studio's Gemini API (generativelanguage REST).
                    Uses GEMINI_API_KEY and is tuned for the FREE tier:
                    concurrency defaults to 1, 429s are retried honoring the
                    Retry-After header, and inline images are subsampled to
                    stay under the free tier's 20 MB per-request cap.

Input modes:
  --mode sheet (default)   one contact-sheet image of the clip's frames
                 (clip_sheet.py); cheapest in tokens, best for Gemini.
  --mode frames            send an ordered JPEG sequence per clip, at the
                 target rate --fps (default 1). If the clip folder already
                 has frame_*.jpg files they are subsampled evenly to that
                 rate (e.g. 20 pre-existing frames with --fps 1 -> frames
                 1,5,9,13,17); otherwise frames are extracted from the clip
                 video at --fps.
  --mode video             send each clip as a base64 video part; if the
                 server rejects it (HTTP 400), automatically retry that
                 clip with frames.

--max-tokens defaults to uncapped (the parameter is omitted from the request
and the server decides); pass an explicit value to cap generation.

Model selection: by default the script queries {endpoint}/models and uses
the currently loaded model if one is there; otherwise it falls back to
unsloth/Qwen3.8-27B-GGUF. An explicit --model always wins.

Thinking control (Qwen3-style models), default --thinking on:
  --thinking on   -> chat_template_kwargs: {"enable_thinking": true}
  --thinking off  -> chat_template_kwargs: {"enable_thinking": false}
Budget/effort specifics are intentionally not set per request — configure
them at model load time on the server side.

--extra-body '{...}'  raw JSON deep-merged into the request, last wins —
                      escape hatch for server-specific parameters

Defaults: model = currently loaded one (else unsloth/Qwen3.8-27B-GGUF), mode
frames @1 fps, thinking on, concurrency 1, max_tokens uncapped, temperature
omitted (server default).

Examples:
  python classify_curling.py runs/game_20261007_150300      # defaults (openai)
  python classify_curling.py runs/game_20261007_150300 --fps 2 --thinking off
  python classify_curling.py <run_dir>/clip_007/clip_007.mp4 --mode video
  python classify_curling.py runs/game_20261007_150300 --dry-run

  # Google Gemini (AI Studio) — free tier; needs GEMINI_API_KEY in .env:
  python classify_curling.py runs/<run> --backend gemini
  python classify_curling.py runs/<run> --backend gemini --limit 5
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import os
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import requests
from pydantic import ValidationError

from vp_common import (
    ENV_FILE,
    PROMPTS_DIR,
    VIDEO_MIME_BY_EXT,
    ClipJudgment,
    b64_data_uri,
    deep_merge,
    extract_frames,
    find_frames,
    find_videos,
    load_env_file,
    load_system_prompt,
    parse_model_json,
    probe_duration,
    resolve_thinking,
    subsample_frames,
)


DEFAULT_ENDPOINT = "http://127.0.0.1:8888/v1"
DEFAULT_MODEL = "unsloth/Qwen3.8-27B-GGUF"
DEFAULT_PROMPT_FILE = PROMPTS_DIR / "scenedetect_throws.md"

USER_PROMPT = (
    "Analyze this short clip and decide whether it contains a wheelchair-"
    "curling throw, exactly as defined in your instructions. Respond with "
    "ONLY the JSON object."
)

# --------------------------------------------------------------------------- #
# Gemini (Google AI Studio) backend — tuned for the FREE tier
# --------------------------------------------------------------------------- #

GEMINI_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta"
# Auto-picked when --model / the GUI combo are left blank. gemini-3.8-flash is
# the validated default; gemini-4-hydrogen (newest free tier) sits above it.
GEMINI_DEFAULT_MODEL = "gemini-3.8-flash"
# Static model list shown in the GUI WITHOUT an API call (the newest / most
# useful free-tier options first). The Refresh button fetches the full live
# account list on demand (there are more, e.g. gemini-4-argon/carbon/neon).
GEMINI_MODELS = (
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
)

# Free-tier compliance. Google's per-model RPM/RPD are shown in AI Studio and
# are not guaranteed, so we enforce a hard client-side ceiling of at most
# GEMINI_MAX_RPM requests per minute (a process-wide rate limiter shared by the
# CLI and GUI), on top of concurrency defaulting to 1. Retries honor a
# Retry-After header (429 or 5xx) so a throttled endpoint backs off cleanly.
# Paid plans set the GEMINI_PAID env var (off by default) to lift the
# client-side ceiling so the concurrency knob parallelizes freely; the
# server's own quotas then surface as 429s, which Retry-After still backs off.
# The other hard cap is request size — inline media must fit in 20 MB per
# request; we keep an 18 MB margin for prompt text + JSON and subsample frames
# to stay under it. Prefer one contact sheet per clip (--mode sheet) over a
# frame sequence: same information, far fewer tokens and a faster call.
GEMINI_MAX_RPM = 5
GEMINI_MAX_INLINE_BYTES = 18 * 1024 * 1024


class RateLimiter:
    """Thread-safe gate enforcing a minimum interval between admitted calls.

    Each wait() blocks until at least `min_interval` seconds have elapsed since
    the previous call was admitted, then admits this one and schedules the next
    slot. Even with many concurrent callers this caps throughput to roughly
    60 / min_interval requests per minute.
    """

    def __init__(self, min_interval: float) -> None:
        """Record the minimum interval (seconds) between admitted calls."""
        self._min_interval = min_interval
        self._lock = threading.Lock()
        self._next_ok = 0.0

    def wait(self) -> None:
        """Block until this caller's slot is free, then admit it."""
        with self._lock:
            now = time.monotonic()
            ready = max(now, self._next_ok)
            self._next_ok = ready + self._min_interval
            delay = ready - now
        if delay > 0:
            time.sleep(delay)


# Process-wide Gemini throttle: at most GEMINI_MAX_RPM requests/minute.
_GEMINI_LIMITER = RateLimiter(60.0 / GEMINI_MAX_RPM)


def gemini_paid() -> bool:
    """True when the GEMINI_PAID env var marks a paid plan.

    Off by default; accepted truthy values are 1/true/yes/on.
    """
    return (os.environ.get("GEMINI_PAID") or "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def gemini_limiter() -> RateLimiter | None:
    """The free-tier process-wide throttle, or None on a paid plan.

    Paid tiers carry far higher server-side ceilings, so GEMINI_PAID lifts
    the client cap and the concurrency setting parallelizes freely; 429s
    from the server still back off via Retry-After in post_with_retries.
    """
    return None if gemini_paid() else _GEMINI_LIMITER


ERR_UNAUTHENTICATED = (
    "HTTP 401 Not authenticated — set --api-key, the OPENAI_API_KEY env var,"
    " or .env"
)
ERR_UNAUTHENTICATED_GEMINI = (
    "HTTP 401 Not authenticated — set --api-key, the GEMINI_API_KEY env var,"
    " or GEMINI_API_KEY in .env"
)
ERR_HTTP_ERROR = "HTTP {status}: {body}"


class EndpointError(RuntimeError):
    """The inference endpoint failed a request or returned an error status."""


# --------------------------------------------------------------------------- #
# Request building
# --------------------------------------------------------------------------- #


def _media_items(
    clip: Path, mode: str, fps: float, jpeg_q: int
) -> tuple[list[tuple[Path, str]], str]:
    """Select the media files to send for a clip, backend-agnostic.

    Returns ([(path, mime), ...] in temporal order, note). `mode` is "video"
    (the clip file itself), "sheet" (one contact-sheet image), or "frames"
    (an ordered JPEG sequence). Frame selection lives here once so the OpenAI
    and Gemini request builders never duplicate it.
    """
    clip = Path(clip)
    if mode == "video":
        mime = VIDEO_MIME_BY_EXT.get(clip.suffix.lower(), "video/mp4")
        return [(clip, mime)], "video"
    if mode == "sheet":
        import clip_sheet as cs  # noqa: PLC0415 — keeps cv2 out of the hot path

        base = clip if clip.is_dir() else clip.parent
        sheet = base / "sheet.jpg"
        if not sheet.is_file():
            outs = cs.make_sheet(base)
            if not outs:
                msg = f"no frame_*.jpg to sheet in {base}"
                raise RuntimeError(msg)
            sheet = outs[0]
        return [(sheet, "image/jpeg")], "sheet (all frames in one image)"
    # frames mode
    if clip.is_dir():
        # Frame-only clip set (condensed/, cut_clips*/): send the recipe
        # frames as-is — there is no video to subsample against.
        frames = find_frames(clip)
        note = f"frames (pre-existing in {clip.name})"
    else:
        frames = find_frames(clip.parent)
        if not frames:
            frames = extract_frames(clip, fps, jpeg_q)
            note = f"frames (extracted @ {fps:g} fps)"
        else:
            duration = probe_duration(clip) or 0.0
            frames = subsample_frames(frames, duration, fps)
            note = f"frames (pre-existing, subsampled to {fps:g} fps)"
    return [(f, "image/jpeg") for f in frames], note


def _openai_parts(items: list[tuple[Path, str]]) -> list[dict]:
    """Serialize selected media as OpenAI image_url parts (text first)."""
    return [{"type": "text", "text": USER_PROMPT}] + [
        {"type": "image_url", "image_url": {"url": b64_data_uri(p, m)}}
        for p, m in items
    ]


def video_content(clip: Path) -> list[dict]:
    """Build the message content for sending a clip as a base64 video part."""
    items, _note = _media_items(clip, "video", 0.0, 4)
    return _openai_parts(items)


def frames_content(
    clip: Path, fps: float, jpeg_q: int
) -> tuple[list[dict], str]:
    """Build the message content for an ordered JPEG frame sequence.

    Uses the clip folder's existing frame_*.jpg files if present (evenly
    subsampled to `fps`), otherwise extracts frames from the clip video at
    `fps`. Returns (parts, note) where note describes how the frames were
    obtained.
    """
    items, note = _media_items(clip, "frames", fps, jpeg_q)
    return _openai_parts(items), note


def sheet_content(clip: Path) -> tuple[list[dict], str]:
    """Build the message content for a contact sheet of the clip's frames.

    One image instead of a frame sequence (clip_sheet.py output): reuses
    <clip dir>/sheet.jpg when present, otherwise builds it from the
    clip's frame_*.jpg files.
    """
    items, note = _media_items(clip, "sheet", 0.0, 4)
    return _openai_parts(items), note


def resolved_max_tokens(args: argparse.Namespace) -> int | None:
    """Return the effective max_tokens for the request, or None if uncapped.

    0 (the default) means uncapped: the parameter is omitted from the request
    and the server decides. Thinking models need headroom, so no auto-cap.
    """
    return args.max_tokens if args.max_tokens > 0 else None


def detect_loaded_model(endpoint: str, headers: dict) -> list[str]:
    """GET {endpoint}/models and return the ids of currently loaded models.

    Returns [] on any failure (wrong status, unreachable server, bad JSON) —
    model detection is best-effort and must never break a run.
    """
    url = endpoint.rstrip("/") + "/models"
    try:
        r = requests.get(url, headers=headers, timeout=5)
        if r.status_code != 200:
            return []
        data = r.json().get("data", [])
        return [m["id"] for m in data if isinstance(m, dict) and m.get("id")]
    except (requests.RequestException, ValueError):
        return []


def build_payload(
    args: argparse.Namespace, system_prompt: str, user_content: list[dict]
) -> dict:
    """Build the chat-completions request payload from resolved settings.

    The --extra-body JSON object (if given) is deep-merged into the payload
    last, so it wins over every other field.
    """
    ct_kwargs, top = resolve_thinking(args.thinking)
    max_tokens = resolved_max_tokens(args)
    payload: dict = {
        "model": args.model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
    }
    if args.temperature is not None:
        payload["temperature"] = args.temperature
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens
    if ct_kwargs:
        payload["chat_template_kwargs"] = ct_kwargs
    payload.update(top)
    if args.extra_body:
        try:
            payload = deep_merge(payload, json.loads(args.extra_body))
        except json.JSONDecodeError as e:
            sys.exit(f"error: --extra-body is not valid JSON: {e}")
    return payload


# --------------------------------------------------------------------------- #
# Gemini (Google AI Studio) request building
# --------------------------------------------------------------------------- #


def resolve_gemini_key(flag_value: str | None = None) -> str | None:
    """Resolve the Gemini API key.

    Priority: --api-key flag > GEMINI_API_KEY / GOOGLE_API_KEY env vars >
    .env; an empty or placeholder value resolves to None.
    """
    key = (
        flag_value
        or os.environ.get("GEMINI_API_KEY")
        or os.environ.get("GOOGLE_API_KEY")
        or load_env_file(ENV_FILE).get("GEMINI_API_KEY")
    )
    if key in (None, "", "your-api-key-here"):
        return None
    return key


def gemini_url(endpoint: str, model: str) -> str:
    """The generateContent URL for one model under a Gemini base endpoint."""
    return f"{endpoint.rstrip('/')}/models/{model}:generateContent"


def detect_gemini_models(endpoint: str, key: str | None) -> list[str]:
    """GET {endpoint}/models and return the account's Gemini model ids.

    Best-effort: returns [] on any failure (bad status, unreachable, bad
    JSON) so model detection never breaks a run. The "models/" prefix is
    stripped to match how --model / the GUI combo name models.
    """
    url = endpoint.rstrip("/") + "/models"
    headers = {"x-goog-api-key": key} if key else {}
    try:
        r = requests.get(url, headers=headers, timeout=15)
        if r.status_code != 200:
            return []
        data = r.json().get("models", [])
    except (requests.RequestException, ValueError):
        return []
    else:
        out: list[str] = []
        for m in data:
            name = m.get("name", "") if isinstance(m, dict) else ""
            if name:
                out.append(name.removeprefix("models/"))
        return out


def _b64_total(encoded: list[tuple[str, str]], idx: list[int]) -> int:
    """Total base64 length of the selected encoded media parts."""
    return sum(len(encoded[i][1]) for i in idx)


def build_gemini_payload(
    args: argparse.Namespace,
    system_prompt: str,
    media_items: list[tuple[Path, str]],
) -> dict:
    """Build a Gemini v1beta generateContent payload from selected media.

    Field names follow the REST contract: camelCase for top-level and
    generationConfig (contents/systemInstruction/generationConfig,
    maxOutputTokens/responseMimeType); inlineData/mimeType for media parts.
    Inline images are subsampled to stay under the free tier's 20 MB cap.
    --extra-body is deep-merged last as an escape hatch (e.g. thinkingConfig).
    """
    encoded = [
        (m, base64.b64encode(Path(p).read_bytes()).decode("ascii"))
        for p, m in media_items
    ]
    idx = list(range(len(encoded)))
    while len(idx) > 1 and _b64_total(encoded, idx) > GEMINI_MAX_INLINE_BYTES:
        idx = idx[::2]
    parts: list[dict] = [
        {"inlineData": {"mimeType": encoded[j][0], "data": encoded[j][1]}}
        for j in idx
    ]
    parts.append({"text": USER_PROMPT})
    gen_config: dict = {"responseMimeType": "application/json"}
    if args.temperature is not None:
        gen_config["temperature"] = args.temperature
    mt = resolved_max_tokens(args)
    if mt is not None:
        gen_config["maxOutputTokens"] = mt
    payload: dict = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": gen_config,
    }
    if system_prompt:
        payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}
    if args.extra_body:
        try:
            payload = deep_merge(payload, json.loads(args.extra_body))
        except json.JSONDecodeError as e:
            sys.exit(f"error: --extra-body is not valid JSON: {e}")
    return payload


# --------------------------------------------------------------------------- #
# Per-clip classification
# --------------------------------------------------------------------------- #


def post_with_retries(
    session: requests.Session,
    url: str,
    headers: dict,
    payload: dict,
    args: argparse.Namespace,
    rate_limiter: RateLimiter | None = None,
) -> requests.Response:
    """POST the payload, retrying on network errors, 5xx and 429 responses.

    Returns the first response whose status is below 500 and not 429; after
    `args.retries` attempts raises EndpointError with the last failure. A 429
    or 5xx may carry a Retry-After header (seconds); when present it is honored
    (capped at 60 s) so throttled endpoints back off cleanly instead of being
    hammered. When a rate_limiter is given it gates every attempt (including
    retries), so the caller's per-minute cap holds even under retry storms or
    concurrency.
    """
    last_err = "request failed"
    for attempt in range(1, args.retries + 1):
        if rate_limiter is not None:
            rate_limiter.wait()
        r: requests.Response | None = None
        try:
            r = session.post(
                url, headers=headers, json=payload, timeout=args.timeout
            )
            if r.status_code < 500 and r.status_code != 429:
                return r
            last_err = f"HTTP {r.status_code}: {r.text[:300]}"
        except requests.RequestException as e:
            last_err = str(e)
        if attempt < args.retries:
            delay = 2 * attempt
            if r is not None and (
                r.status_code == 429 or r.status_code >= 500
            ):
                retry_after = _retry_after_seconds(r)
                if retry_after is not None:
                    delay = max(delay, min(retry_after, 60.0))
            time.sleep(delay)
    raise EndpointError(last_err)


def _retry_after_seconds(resp: requests.Response) -> float | None:
    """Parse a Retry-After header as seconds, or None if absent/invalid."""
    raw = resp.headers.get("Retry-After")
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def check_response(resp: requests.Response) -> None:
    """Raise EndpointError unless the endpoint answered with HTTP 200."""
    if resp.status_code == 401:
        raise EndpointError(ERR_UNAUTHENTICATED)
    if resp.status_code != 200:
        raise EndpointError(
            ERR_HTTP_ERROR.format(
                status=resp.status_code, body=resp.text[:300]
            )
        )


def classify_one(
    session: requests.Session,
    url: str,
    headers: dict,
    args: argparse.Namespace,
    system_prompt: str,
    clip: Path,
) -> dict:
    """Classify a single clip and return its results record.

    Expected failures (endpoint errors, frame extraction, bad model output)
    are recorded in the record's "error" field instead of being raised, so
    one bad clip never aborts the run.
    """
    t0 = time.monotonic()
    rec: dict = {
        "clip": str(clip),
        "is_curling_throw": None,
        "confidence": None,
        "reason": None,
        "description": None,
        "thinking_text": None,
        "raw_answer": None,
        "input_mode_used": None,
        "n_input_items": None,
        "latency_s": None,
        "finish_reason": None,
        "tokens": None,
        "error": None,
    }
    try:
        if args.mode == "video":
            content = video_content(clip)
            rec["input_mode_used"] = "video"
        elif args.mode == "sheet":
            content, note = sheet_content(clip)
            rec["input_mode_used"] = note
        else:
            content, note = frames_content(clip, args.fps, args.jpeg_q)
            rec["input_mode_used"] = note
        rec["n_input_items"] = len(content) - 1

        payload = build_payload(args, system_prompt, content)
        resp = post_with_retries(session, url, headers, payload, args)
        if resp.status_code == 400 and args.mode == "video":
            # Server rejected the video part -> retry this clip with frames.
            content, note = frames_content(clip, args.fps, args.jpeg_q)
            rec["input_mode_used"] = (
                f"frames (fallback: {note}, video rejected)"
            )
            rec["n_input_items"] = len(content) - 1
            payload["messages"][1]["content"] = content
            resp = post_with_retries(session, url, headers, payload, args)
        check_response(resp)

        data = resp.json()
        choice = data["choices"][0]
        msg = choice.get("message", {})
        answer = msg.get("content") or ""
        rec["raw_answer"] = answer
        rec["thinking_text"] = msg.get("reasoning_content") or None
        rec["finish_reason"] = choice.get("finish_reason")
        if data.get("usage"):
            u = data["usage"]
            rec["tokens"] = {
                k: u.get(k)
                for k in ("prompt_tokens", "completion_tokens", "total_tokens")
            }

        parsed, err = parse_model_json(answer)
        if err:
            rec["error"] = f"parse error: {err}"
        else:
            try:
                j = ClipJudgment.model_validate(parsed)
            except ValidationError as e:
                rec["error"] = "validation error: " + "; ".join(
                    f"{'.'.join(str(x) for x in er['loc']) or '<root>'}: "
                    f"{er['msg']}"
                    for er in e.errors()
                )
            else:
                rec["is_curling_throw"] = j.is_curling_throw
                rec["confidence"] = round(j.confidence, 4)
                rec["reason"] = j.reason
                rec["description"] = j.description
    except (
        requests.RequestException,
        OSError,
        RuntimeError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
    ) as e:  # record per-clip failures and keep going
        rec["error"] = str(e)
    rec["latency_s"] = round(time.monotonic() - t0, 2)
    return rec


def _map_finish_reason(reason: object) -> str | None:
    """Map a Gemini finishReason to the results file's finish_reason vocab."""
    if reason in ("MAX_TOKENS", "MAX_TOKENS_REACHED"):
        return "length"
    if reason == "STOP":
        return "stop"
    return reason if isinstance(reason, str) else None


def classify_one_gemini(
    session: requests.Session,
    key: str | None,
    args: argparse.Namespace,
    system_prompt: str,
    clip: Path,
) -> dict:
    """Classify one clip via the Gemini REST API (free-tier friendly).

    Mirrors classify_one's record shape so results are interchangeable across
    backends. Expected failures (auth, rate limit after retries, frame
    extraction, bad model output) are recorded in "error", never raised.
    """
    t0 = time.monotonic()
    rec: dict = {
        "clip": str(clip),
        "is_curling_throw": None,
        "confidence": None,
        "reason": None,
        "description": None,
        "thinking_text": None,
        "raw_answer": None,
        "input_mode_used": None,
        "n_input_items": None,
        "latency_s": None,
        "finish_reason": None,
        "tokens": None,
        "error": None,
    }
    try:
        items, note = _media_items(clip, args.mode, args.fps, args.jpeg_q)
        rec["input_mode_used"] = note
        rec["n_input_items"] = len(items)
        payload = build_gemini_payload(args, system_prompt, items)
        headers = {"Content-Type": "application/json"}
        if key:
            headers["x-goog-api-key"] = key
        url = gemini_url(args.endpoint, args.model)
        resp = post_with_retries(
            session, url, headers, payload, args, gemini_limiter()
        )
        if resp.status_code == 401:
            raise EndpointError(ERR_UNAUTHENTICATED_GEMINI)
        check_response(resp)

        data = resp.json()
        cands = data.get("candidates")
        cand = (
            cands[0]
            if isinstance(cands, list) and cands and isinstance(cands[0], dict)
            else {}
        )
        parts = (cand.get("content") or {}).get("parts") or []
        answer = "".join(
            p.get("text", "") for p in parts if isinstance(p, dict)
        )
        rec["raw_answer"] = answer or None
        rec["finish_reason"] = _map_finish_reason(cand.get("finishReason"))
        usage = data.get("usageMetadata")
        if isinstance(usage, dict):
            rec["tokens"] = {
                "prompt_tokens": usage.get("promptTokenCount"),
                "completion_tokens": usage.get("candidatesTokenCount"),
                "total_tokens": usage.get("totalTokenCount"),
            }

        parsed, err = parse_model_json(answer)
        if err:
            rec["error"] = f"parse error: {err}"
        else:
            try:
                j = ClipJudgment.model_validate(parsed)
            except ValidationError as e:
                rec["error"] = "validation error: " + "; ".join(
                    f"{'.'.join(str(x) for x in er['loc']) or '<root>'}: "
                    f"{er['msg']}"
                    for er in e.errors()
                )
            else:
                rec["is_curling_throw"] = j.is_curling_throw
                rec["confidence"] = round(j.confidence, 4)
                rec["reason"] = j.reason
                rec["description"] = j.description
    except (
        requests.RequestException,
        OSError,
        RuntimeError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
    ) as e:  # record per-clip failures and keep going
        rec["error"] = str(e)
    rec["latency_s"] = round(time.monotonic() - t0, 2)
    return rec


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def main() -> None:
    """CLI entry point: parse args, classify clips, write the results JSON."""
    ap = argparse.ArgumentParser(
        description=(
            "Classify clips as wheelchair-curling throws via an LLM endpoint "
            "(an OpenAI-compatible server, or Google Gemini)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(__doc__ or "").split("Examples:", 1)[-1],
    )
    ap.add_argument(
        "path",
        help="clip file, flat dir of clips, or preprocessing run dir "
        "(searched recursively)",
    )
    ap.add_argument(
        "--backend",
        choices=["openai", "gemini"],
        default="openai",
        help=(
            "inference backend: openai = OpenAI-compatible /chat/completions "
            f"(default); gemini = Google AI Studio (needs GEMINI_API_KEY, "
            f"default model {GEMINI_DEFAULT_MODEL}, free-tier friendly)"
        ),
    )
    ap.add_argument(
        "--endpoint",
        default=DEFAULT_ENDPOINT,
        help=(
            "base URL: OpenAI-compatible for --backend openai "
            f"(default {DEFAULT_ENDPOINT}); Gemini base for --backend gemini "
            f"(default {GEMINI_ENDPOINT})"
        ),
    )
    ap.add_argument(
        "--model",
        default=None,
        help="model id to send; default: the currently loaded model on the "
        f"server (detected via /models), else {DEFAULT_MODEL}",
    )
    ap.add_argument(
        "--api-key", default=None, help="API key (default: $OPENAI_API_KEY)"
    )
    ap.add_argument(
        "--mode",
        choices=["frames", "video", "sheet"],
        default="sheet",
        help="sheet = one contact-sheet image of the clip's frames (default, "
        "clip_sheet.py); frames = JPEG sequence at --fps; video = base64 "
        "video part with auto-fallback to frames",
    )
    ap.add_argument(
        "--fps",
        type=float,
        default=1.0,
        help="target frame rate for what the model sees: extraction rate "
        "when no frames exist, even subsampling of pre-existing frames "
        "otherwise (default 1)",
    )
    ap.add_argument(
        "--jpeg-q",
        type=int,
        default=4,
        help="mjpeg quality for extracted frames, 2..31",
    )
    ap.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="sampling temperature; omitted by default so the loaded "
        "model's own default applies",
    )
    ap.add_argument(
        "--max-tokens",
        type=int,
        default=0,
        help="0 = uncapped: parameter omitted from the request, server "
        "decides (default)",
    )
    ap.add_argument(
        "--thinking",
        choices=["on", "off"],
        default="on",
        help="thinking on/off (default on); budget/effort are set at model "
        "load time",
    )
    ap.add_argument(
        "--extra-body",
        default=None,
        help="raw JSON object deep-merged into the request payload, "
        "last wins, e.g. '{\"top_p\": 0.9}'",
    )
    ap.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="parallel requests (default 1 — safe for a self-hosted "
        "single-stream server)",
    )
    ap.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        help="per-request timeout in seconds",
    )
    ap.add_argument(
        "--retries",
        type=int,
        default=3,
        help="attempts per request on network/5xx/429 errors",
    )
    ap.add_argument(
        "--system-prompt",
        default=str(DEFAULT_PROMPT_FILE),
        help="system prompt: a file path or literal prompt text "
        f"(default {DEFAULT_PROMPT_FILE}; older variants live in "
        "experiments/prompts/)",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=None,
        help="only process the first N clips",
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=None,
        help="results JSON path (default: "
        "results_<model>_<thinking>_<timestamp>.json next to the input)",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="show discovered clips and resolved settings; send nothing",
    )
    args = ap.parse_args()

    try:
        system_prompt = load_system_prompt(args.system_prompt)
    except OSError as e:
        sys.exit(
            f"error: cannot read system prompt file {args.system_prompt}: {e}"
        )
    clips = find_videos(Path(args.path))
    if not clips:
        sys.exit(f"error: no video files found at {args.path}")
    if args.limit:
        clips = clips[: args.limit]

    ct_kwargs, top = resolve_thinking(args.thinking)
    backend = args.backend

    if backend == "gemini":
        # Fall back to the Gemini base URL + default model when the user left
        # the OpenAI defaults in place.
        if args.endpoint == DEFAULT_ENDPOINT:
            args.endpoint = GEMINI_ENDPOINT
        key = resolve_gemini_key(args.api_key)
        if not key:
            sys.exit(
                "error: no Gemini API key — set --api-key, $GEMINI_API_KEY,"
                " or GEMINI_API_KEY in .env"
            )
        headers = {"Content-Type": "application/json"}
        url = None  # Gemini builds a per-model URL from args.model
        model_source = "flag"
        if not args.model:
            args.model = GEMINI_DEFAULT_MODEL
            model_source = f"default ({GEMINI_DEFAULT_MODEL})"
    else:
        # OpenAI-compatible key resolution (flag > env var > .env; real env
        # vars win over .env).
        key = (
            args.api_key
            or os.environ.get("OPENAI_API_KEY")
            or load_env_file(ENV_FILE).get("OPENAI_API_KEY")
        )
        if key == "your-api-key-here":  # untouched placeholder in .env
            key = None
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        url = args.endpoint.rstrip("/") + "/chat/completions"

        # Model selection: explicit --model wins, else the currently loaded
        # model, else default.
        model_source = "flag"
        if not args.model:
            loaded = detect_loaded_model(args.endpoint, headers)
            if loaded:
                args.model = loaded[0]
                model_source = f"loaded from server ({len(loaded)} loaded)"
            else:
                args.model = DEFAULT_MODEL
                model_source = (
                    "default (no loaded model detected; fallback "
                    f"{DEFAULT_MODEL})"
                )

    if args.dry_run:
        dry = {
            "n_clips": len(clips),
            "clips": [str(c) for c in clips],
            "settings": {
                "backend": backend,
                "endpoint": args.endpoint,
                "model": args.model,
                "model_source": model_source,
                "mode": args.mode,
                "fps": args.fps,
                "temperature": args.temperature,
                "max_tokens": resolved_max_tokens(args),
                "thinking_level": args.thinking,
                **(
                    {"chat_template_kwargs": ct_kwargs}
                    if backend == "openai"
                    else {}
                ),
                **top,
                "concurrency": args.concurrency,
                "system_prompt_file": str(args.system_prompt),
            },
        }
        print(json.dumps(dry, indent=2))
        return

    base_dir = Path(args.path).resolve()
    if not base_dir.is_dir():
        base_dir = base_dir.parent
    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    out_name = (
        f"results_{args.model.replace('/', '_')}_{args.thinking}_{ts}.json"
    )
    out_path = args.output or base_dir / out_name

    mt = resolved_max_tokens(args)
    print(
        f"{len(clips)} clips | backend={backend} endpoint={args.endpoint} "
        f"model={args.model} [{model_source}]"
    )
    temp = "server default" if args.temperature is None else args.temperature
    max_tok = "uncapped" if mt is None else mt
    print(
        f"mode={args.mode} fps={args.fps:g} thinking={args.thinking} "
        f"temp={temp} max_tokens={max_tok} concurrency={args.concurrency}"
    )

    def submit_one(sess: requests.Session, c: Path) -> dict:
        """Classify one clip on the active backend (openai or gemini)."""
        if backend == "gemini":
            return classify_one_gemini(sess, key, args, system_prompt, c)
        if url is None:  # defensive; the openai branch always sets a URL
            msg = "no endpoint URL resolved"
            raise RuntimeError(msg)
        return classify_one(sess, url, headers, args, system_prompt, c)

    results: list[dict | None] = [None] * len(clips)
    done = 0
    with (
        requests.Session() as session,
        concurrent.futures.ThreadPoolExecutor(
            max_workers=args.concurrency
        ) as ex,
    ):
        futs = {
            ex.submit(submit_one, session, c): i for i, c in enumerate(clips)
        }
        for fut in concurrent.futures.as_completed(futs):
            i = futs[fut]
            rec = fut.result()
            results[i] = rec
            done += 1
            labels = {True: "YES", False: "no ", None: "?   "}
            label = labels[rec["is_curling_throw"]]
            conf = (
                f" conf={rec['confidence']}"
                if rec["confidence"] is not None
                else ""
            )
            err = f"  ERROR: {rec['error']}" if rec["error"] else ""
            print(
                f"[{done}/{len(clips)}] "
                f"{Path(rec['clip']).parent.name} -> {label}{conf} "
                f"{rec['latency_s']}s{err}"
            )

    completed = [r for r in results if r is not None]
    n_yes = sum(1 for r in completed if r["is_curling_throw"] is True)
    n_no = sum(1 for r in completed if r["is_curling_throw"] is False)
    n_err = sum(1 for r in completed if r["error"])

    doc = {
        "run": {
            "timestamp_utc": (datetime.now(UTC).isoformat(timespec="seconds")),
            "backend": backend,
            "endpoint": args.endpoint,
            "model": args.model,
            "model_source": model_source,
            "mode": args.mode,
            "fps": args.fps,
            "temperature": args.temperature,
            "max_tokens": resolved_max_tokens(args),
            "thinking": {
                "level": args.thinking,
                **(
                    {"chat_template_kwargs": ct_kwargs}
                    if backend == "openai" and ct_kwargs
                    else {}
                ),
                **top,
            },
            "concurrency": args.concurrency,
            "system_prompt_file": str(args.system_prompt),
            "n_clips": len(clips),
            "n_yes": n_yes,
            "n_no": n_no,
            "n_errors": n_err,
        },
        "results": results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"\nyes={n_yes} no={n_no} errors={n_err}")
    print(f"results -> {out_path}")


if __name__ == "__main__":
    main()
