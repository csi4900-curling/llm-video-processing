#!/usr/bin/env python3
"""Classify wheelchair-curling throws via an OpenAI-compatible endpoint.

Given a clip file, a flat directory of clips, or a preprocessing run dir
(searched recursively), queries the local inference server (default
http://127.0.0.1:8888/v1) and asks the model whether each clip contains a
wheelchair-curling throw. Requests are independent and run concurrently.
Results are written to a per-run JSON file with full run metadata (model,
endpoint, thinking settings, temperature, fps, ...).

Input modes:
  --mode frames (default)  send an ordered JPEG sequence per clip, at the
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
  python classify_curling.py runs/game_20261007_150300      # defaults
  python classify_curling.py runs/game_20261007_150300 --fps 2 --thinking off
  python classify_curling.py <run_dir>/clip_007/clip_007.mp4 --mode video
  python classify_curling.py runs/game_20261007_150300 --dry-run
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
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
DEFAULT_PROMPT_FILE = PROMPTS_DIR / "wheelchair_curling.md"

USER_PROMPT = (
    "Analyze this short clip and decide whether it contains a wheelchair-"
    "curling throw, exactly as defined in your instructions. Respond with "
    "ONLY the JSON object."
)

ERR_UNAUTHENTICATED = (
    "HTTP 401 Not authenticated — set --api-key, the OPENAI_API_KEY env var,"
    " or .env"
)
ERR_HTTP_ERROR = "HTTP {status}: {body}"


class EndpointError(RuntimeError):
    """The inference endpoint failed a request or returned an error status."""


# --------------------------------------------------------------------------- #
# Request building
# --------------------------------------------------------------------------- #


def video_content(clip: Path) -> list[dict]:
    """Build the message content for sending a clip as a base64 video part."""
    mime = VIDEO_MIME_BY_EXT.get(Path(clip).suffix.lower(), "video/mp4")
    return [
        {"type": "text", "text": USER_PROMPT},
        {"type": "image_url", "image_url": {"url": b64_data_uri(clip, mime)}},
    ]


def frames_content(
    clip: Path, fps: float, jpeg_q: int
) -> tuple[list[dict], str]:
    """Build the message content for an ordered JPEG frame sequence.

    Uses the clip folder's existing frame_*.jpg files if present (evenly
    subsampled to `fps`), otherwise extracts frames from the clip video at
    `fps`. Returns (parts, note) where note describes how the frames were
    obtained.
    """
    clip = Path(clip)
    frames = find_frames(clip.parent)
    if not frames:
        frames = extract_frames(clip, fps, jpeg_q)
        note = f"frames (extracted @ {fps:g} fps)"
    else:
        duration = probe_duration(clip) or 0.0
        frames = subsample_frames(frames, duration, fps)
        note = f"frames (pre-existing, subsampled to {fps:g} fps)"
    parts: list[dict] = [{"type": "text", "text": USER_PROMPT}]
    parts += [
        {
            "type": "image_url",
            "image_url": {"url": b64_data_uri(f, "image/jpeg")},
        }
        for f in frames
    ]
    return parts, note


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
# Per-clip classification
# --------------------------------------------------------------------------- #


def post_with_retries(
    session: requests.Session,
    url: str,
    headers: dict,
    payload: dict,
    args: argparse.Namespace,
) -> requests.Response:
    """POST the payload, retrying on network errors, 5xx and 429 responses.

    Returns the first response whose status is below 500 and not 429; after
    `args.retries` attempts raises EndpointError with the last failure.
    """
    last_err = "request failed"
    for attempt in range(1, args.retries + 1):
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
            time.sleep(2 * attempt)
    raise EndpointError(last_err)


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


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def main() -> None:
    """CLI entry point: parse args, classify clips, write the results JSON."""
    ap = argparse.ArgumentParser(
        description=(
            "Classify clips as wheelchair-curling throws via an "
            "OpenAI-compatible endpoint."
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
        "--endpoint",
        default=DEFAULT_ENDPOINT,
        help=f"OpenAI-compatible base URL (default {DEFAULT_ENDPOINT})",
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
        choices=["frames", "video"],
        default="frames",
        help="frames = JPEG sequence at --fps (default); video = base64 "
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
        f"(default {DEFAULT_PROMPT_FILE}; minimalist variant: "
        "prompts/wheelchair_curling_minimal.md)",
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

    # Key resolution (flag > env var > .env; real env vars win over .env).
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
                f"default (no loaded model detected; fallback {DEFAULT_MODEL})"
            )

    if args.dry_run:
        dry = {
            "n_clips": len(clips),
            "clips": [str(c) for c in clips],
            "settings": {
                "endpoint": args.endpoint,
                "model": args.model,
                "model_source": model_source,
                "mode": args.mode,
                "fps": args.fps,
                "temperature": args.temperature,
                "max_tokens": resolved_max_tokens(args),
                "thinking_level": args.thinking,
                "chat_template_kwargs": ct_kwargs,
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
        f"{len(clips)} clips | endpoint={args.endpoint} "
        f"model={args.model} [{model_source}]"
    )
    temp = "server default" if args.temperature is None else args.temperature
    max_tok = "uncapped" if mt is None else mt
    print(
        f"mode={args.mode} fps={args.fps:g} thinking={args.thinking} "
        f"temp={temp} max_tokens={max_tok} concurrency={args.concurrency}"
    )

    results: list[dict | None] = [None] * len(clips)
    done = 0
    with (
        requests.Session() as session,
        concurrent.futures.ThreadPoolExecutor(
            max_workers=args.concurrency
        ) as ex,
    ):
        futs = {
            ex.submit(
                classify_one, session, url, headers, args, system_prompt, c
            ): i
            for i, c in enumerate(clips)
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
            "endpoint": args.endpoint,
            "model": args.model,
            "model_source": model_source,
            "mode": args.mode,
            "fps": args.fps,
            "temperature": args.temperature,
            "max_tokens": resolved_max_tokens(args),
            "thinking": {
                "level": args.thinking,
                **({"chat_template_kwargs": ct_kwargs} if ct_kwargs else {}),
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
