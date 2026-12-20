#!/usr/bin/env python3
"""Offline smoke test: synthetic video -> split -> frames -> classify.

Runs against a local stub server; never contacts the real inference
endpoint. Run from anywhere:
    python tests/smoke_test.py
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from pydantic import ValidationError  # noqa: E402

import gpu_lb  # noqa: E402
from gpu_lb import (  # noqa: E402
    Backend,
    Balancer,
    backend_env,
    build_command,
    local_gguf_models,
    port_free,
)
from vp_common import (  # noqa: E402
    FFMPEG,
    ClipJudgment,
    find_frames,
    parse_model_json,
    probe_duration,
    resolve_thinking,
    subsample_frames,
)


PASS: list[str] = []


class CheckError(AssertionError):
    """A named smoke-test check failed (or a helper command crashed)."""


ERR_CHECK_FAILED = "FAILED: {name} {detail}"
ERR_CMD_FAILED = "command failed: {cmd}\nstdout:\n{stdout}\nstderr:\n{stderr}"


def check(name: str, *, cond: bool, detail: str = "") -> None:
    """Record a passing check; raise CheckError on the first failure."""
    if not cond:
        raise CheckError(ERR_CHECK_FAILED.format(name=name, detail=detail))
    PASS.append(name)
    print(f"  ok  {name}")


def run(cmd: list[str]) -> subprocess.CompletedProcess:
    """Run a command; raise CheckError with its output on failure."""
    r = subprocess.run(
        cmd, capture_output=True, text=True, check=False, cwd=PROJECT_ROOT
    )
    if r.returncode != 0:
        raise CheckError(
            ERR_CMD_FAILED.format(
                cmd=" ".join(cmd), stdout=r.stdout, stderr=r.stderr
            )
        )
    return r


# --------------------------------------------------------------------------- #
# Stub OpenAI-compatible server: rejects video parts (400), serves frames.
# --------------------------------------------------------------------------- #


class StubHandler(BaseHTTPRequestHandler):
    """Stub OpenAI server: rejects video parts (400), serves frames."""

    request_count: ClassVar[int] = 0
    loaded_models: ClassVar[list[str]] = ["loaded-stub-model"]

    def do_GET(self) -> None:
        """Serve /v1/models; everything else is a 404."""
        if self.path.startswith("/v1/models"):
            data = {
                "object": "list",
                "data": [
                    {"id": m, "object": "model"}
                    for m in type(self).loaded_models
                ],
            }
            self._send(200, data)
            return
        self._send(404, {"error": "not found"})

    def do_POST(self) -> None:
        """Answer chat completions; reject requests with video parts."""
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        type(self).request_count += 1
        if b'"data:video/' in body:
            err = {
                "error": {
                    "message": "video input not supported",
                    "type": "invalid_request_error",
                }
            }
            self._send(400, err)
            return
        answer = json.dumps(
            {
                "is_curling_throw": True,
                "confidence": 0.93,
                "reason": "stub: throw visible",
                "description": "stub clip",
            }
        )
        self._send(
            200,
            {
                "id": "stub-1",
                "object": "chat.completion",
                "created": 0,
                "model": "stub-model",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": answer,
                            "reasoning_content": "stub thinking trace",
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 111,
                    "completion_tokens": 22,
                    "total_tokens": 133,
                },
            },
        )

    def _send(self, code: int, obj: dict) -> None:
        """Send a JSON response with the given HTTP status code."""
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Silence per-request logging."""


def main() -> None:
    """Run the full offline pipeline against the stub server."""
    tmp = Path(tempfile.mkdtemp(prefix="vp_smoke_"))
    print(f"temp dir: {tmp}\n")
    try:
        # ---- synthetic 12s source video ----------------------------------- #
        print("[1] generating synthetic 12s video ...")
        src = tmp / "source.mp4"
        run(
            [
                FFMPEG,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=640x360:rate=30",
                "-t",
                "12",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(src),
            ]
        )
        check("source video created", cond=src.stat().st_size > 0)

        # ---- split ------------------------------------------------------- #
        print("[2] splitting into 5s clips ...")
        run(
            [
                sys.executable,
                str(SRC_DIR / "preprocess_video.py"),
                str(src),
                "--output-dir",
                str(tmp),
            ]
        )
        run_dirs = [
            d
            for d in tmp.iterdir()
            if d.is_dir() and d.name.startswith("source_")
        ]
        check(
            "one run dir created",
            cond=len(run_dirs) == 1,
            detail=f"found {run_dirs}",
        )
        run_dir = run_dirs[0]
        clips = sorted(run_dir.glob("clip_*/clip_*.mp4"))
        check(
            "3 clips (5s + 5s + tail)",
            cond=len(clips) == 3,
            detail=f"found {len(clips)}",
        )
        durs = [probe_duration(c) for c in clips]
        dur_bounds = [(4.8, 5.3), (4.8, 5.3), (1.6, 2.4)]
        ok_durs = len(durs) == 3 and all(
            d is not None and lo <= d <= hi
            for d, (lo, hi) in zip(durs, dur_bounds, strict=True)
        )
        check("durations ~5/5/2", cond=ok_durs, detail=f"durations={durs}")

        # ---- frame extraction ------------------------------------------- #
        print("[3] extracting frames @ 4 fps ...")
        run(
            [
                sys.executable,
                str(SRC_DIR / "preprocess_video.py"),
                str(run_dir),
                "--fps",
                "4",
            ]
        )
        counts = [len(list(c.parent.glob("frame_*.jpg"))) for c in clips]
        ok_counts = (
            16 <= counts[0] <= 24
            and 16 <= counts[1] <= 24
            and 4 <= counts[2] <= 12
        )
        check(
            "frame counts ~20/20/8", cond=ok_counts, detail=f"counts={counts}"
        )

        # ---- subsampling -------------------------------------------------- #
        print("[3b] frame subsampling ...")
        frames20 = find_frames(clips[0].parent)
        dur = probe_duration(clips[0]) or 5.0
        picked = subsample_frames(frames20, dur, 1.0)
        expected = [
            "frame_0001.jpg",
            "frame_0005.jpg",
            "frame_0009.jpg",
            "frame_0013.jpg",
            "frame_0017.jpg",
        ]
        check(
            "20 frames @1fps -> 1st,5th,9th,13th,17th",
            cond=[p.name for p in picked] == expected,
            detail=f"got {[p.name for p in picked]}",
        )
        check(
            "20 frames @2fps -> 10 evenly spaced",
            cond=len(subsample_frames(frames20, dur, 2.0)) == 10,
        )
        check(
            "no upsampling when target >= available",
            cond=len(subsample_frames(frames20, dur, 4.0)) == len(frames20),
        )

        # ---- pydantic schema unit checks ------------------------------- #
        print("[4] ClipJudgment schema ...")
        good = {
            "is_curling_throw": False,
            "confidence": 0.8,
            "reason": "r",
            "description": "d",
        }
        check(
            "valid answer accepted",
            cond=ClipJudgment.model_validate(good).is_curling_throw is False,
        )
        j = ClipJudgment.model_validate(
            {
                "is_curling_throw": "yes",
                "confidence": 95,
                "reason": "r",
                "description": "d",
            }
        )
        check("'yes' coerced to True", cond=j.is_curling_throw is True)
        check(
            "0-100 confidence rescaled",
            cond=abs(j.confidence - 0.95) < 1e-9,
            detail=f"got {j.confidence}",
        )
        extra = ClipJudgment.model_validate({**good, "bogus": 1})
        check("extra fields ignored", cond=extra.confidence == 0.8)
        bad_cases = [
            (
                {
                    "is_curling_throw": True,
                    "confidence": 101,
                    "reason": "r",
                    "description": "d",
                },
                "confidence>100",
            ),
            (
                {
                    "is_curling_throw": True,
                    "confidence": -0.5,
                    "reason": "r",
                    "description": "d",
                },
                "negative confidence",
            ),
            (
                {"is_curling_throw": True, "confidence": 0.5, "reason": "r"},
                "missing description",
            ),
            (
                {
                    "is_curling_throw": "maybe",
                    "confidence": 0.5,
                    "reason": "r",
                    "description": "d",
                },
                "non-bool flag",
            ),
        ]
        for bad, why in bad_cases:
            try:
                ClipJudgment.model_validate(bad)
            except ValidationError:
                check(f"rejects {why}", cond=True)
            else:
                check(
                    f"rejects {why}",
                    cond=False,
                    detail="no ValidationError raised",
                )
        fenced = (
            "Sure! ```json\n"
            '{"is_curling_throw": true, "confidence": 0.7, '
            '"reason": "r", "description": "d"}\n```'
        )
        obj, err = parse_model_json(fenced)
        check(
            "fenced JSON parsed",
            cond=(
                err is None
                and obj is not None
                and obj["is_curling_throw"] is True
            ),
        )

        # ---- thinking mapping ------------------------------------------- #
        print("[5] thinking parameter mapping ...")
        ct, top = resolve_thinking("on")
        check(
            "on -> enable_thinking true",
            cond=ct == {"enable_thinking": True} and not top,
        )
        ct, _ = resolve_thinking("off")
        check(
            "off -> enable_thinking false",
            cond=ct == {"enable_thinking": False},
        )

        # ---- classify against the stub (video mode -> frames fallback) --- #
        # Remove clip_002's frames so its fallback exercises extraction, while
        # clip_000/001 exercise subsampling of the 20 pre-existing frames.
        print("[6] classify via stub server (video -> frames fallback) ...")
        for f in clips[2].parent.glob("frame_*.jpg"):
            f.unlink()
        server = ThreadingHTTPServer(("127.0.0.1", 0), StubHandler)
        port = server.server_address[1]
        threading.Thread(target=server.serve_forever, daemon=True).start()

        out_json = tmp / "results.json"
        run(
            [
                sys.executable,
                str(SRC_DIR / "classify_curling.py"),
                str(run_dir),
                "--endpoint",
                f"http://127.0.0.1:{port}/v1",
                "--mode",
                "video",  # rejected by the stub -> frames fallback
                "--concurrency",
                "2",
                "--output",
                str(out_json),
            ]
        )

        doc = json.loads(out_json.read_text())
        r = doc["run"]
        check(
            "metadata: auto-detected currently loaded model",
            cond=(
                r["model"] == "loaded-stub-model"
                and "loaded from server" in r["model_source"]
            ),
            detail=f"model={r['model']} source={r.get('model_source')}",
        )
        check(
            "metadata: default thinking on kwargs",
            cond=r["thinking"]["chat_template_kwargs"]
            == {"enable_thinking": True},
        )
        check(
            "metadata: max_tokens uncapped (null)",
            cond=r["max_tokens"] is None,
        )
        check(
            "metadata: temperature omitted (null)",
            cond=r["temperature"] is None,
        )
        check(
            "metadata: counts",
            cond=(
                r["n_clips"] == 3 and r["n_yes"] == 3 and r["n_errors"] == 0
            ),
            detail=f"run={r}",
        )
        by_name = {
            Path(rec["clip"]).parent.name: rec for rec in doc["results"]
        }
        for name, rec in by_name.items():
            check(
                f"{name}: fallback to frames",
                cond="fallback" in rec["input_mode_used"],
                detail=rec["input_mode_used"],
            )
            check(
                f"{name}: judgment",
                cond=(
                    rec["is_curling_throw"] is True
                    and rec["confidence"] == 0.93
                    and rec["error"] is None
                ),
                detail=f"rec={rec}",
            )
            check(
                f"{name}: thinking + tokens captured",
                cond=(
                    rec["thinking_text"] == "stub thinking trace"
                    and rec["tokens"]["total_tokens"] == 133
                ),
            )
        c0 = by_name["clip_000"]
        check(
            "clip_000: pre-existing frames subsampled to 5 @1fps",
            cond=(
                "pre-existing" in c0["input_mode_used"]
                and c0["n_input_items"] == 5
            ),
            detail=f"{c0['input_mode_used']} n={c0['n_input_items']}",
        )
        c2 = by_name["clip_002"]
        check(
            "clip_002: frames extracted @1fps (2 for the 2s tail)",
            cond=(
                "extracted" in c2["input_mode_used"]
                and c2["n_input_items"] == 2
            ),
            detail=f"{c2['input_mode_used']} n={c2['n_input_items']}",
        )

        # ---- frames mode: subsample pre-existing frames to --fps ------- #
        print("[8] classify in frames mode (--fps 2, existing frames) ...")
        out_json2 = tmp / "results_frames.json"
        run(
            [
                sys.executable,
                str(SRC_DIR / "classify_curling.py"),
                str(run_dir),
                "--endpoint",
                f"http://127.0.0.1:{port}/v1",
                "--model",
                "stub-model",  # explicit --model beats detection
                "--mode",
                "frames",
                "--fps",
                "2",
                "--output",
                str(out_json2),
            ]
        )
        doc2 = json.loads(out_json2.read_text())
        check(
            "explicit --model beats loaded-model detection",
            cond=(
                doc2["run"]["model"] == "stub-model"
                and doc2["run"]["model_source"] == "flag"
            ),
            detail=(
                f"model={doc2['run']['model']} "
                f"source={doc2['run'].get('model_source')}"
            ),
        )
        by_name2 = {
            Path(rec["clip"]).parent.name: rec for rec in doc2["results"]
        }
        check(
            "frames mode: 20-frame clips subsampled to 10 @2fps",
            cond=(
                by_name2["clip_000"]["n_input_items"] == 10
                and by_name2["clip_001"]["n_input_items"] == 10
            ),
            detail=(
                f"n={by_name2['clip_000']['n_input_items']},"
                f"{by_name2['clip_001']['n_input_items']}"
            ),
        )
        check(
            "frames mode: no upsampling (2-frame tail sends all 2)",
            cond=by_name2["clip_002"]["n_input_items"] == 2,
            detail=f"n={by_name2['clip_002']['n_input_items']}",
        )
        check(
            "frames mode: uses pre-existing frames",
            cond=all(
                "pre-existing" in rec["input_mode_used"]
                for rec in doc2["results"]
            ),
        )

        # ---- dry run (defaults) ----------------------------------------- #
        print("[7] dry run ...")
        r = subprocess.run(
            [
                sys.executable,
                str(SRC_DIR / "classify_curling.py"),
                str(run_dir),
                "--endpoint",
                f"http://127.0.0.1:{port}/v1",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            check=False,
            cwd=PROJECT_ROOT,
        )
        check("dry-run exits 0", cond=r.returncode == 0, detail=r.stderr)
        dry = json.loads(r.stdout)
        s = dry["settings"]
        check(
            "dry-run defaults: thinking on, temp+max_tokens omitted, "
            "sheet @1fps, loaded model",
            cond=(
                dry["n_clips"] == 3
                and s["thinking_level"] == "on"
                and s["temperature"] is None
                and s["max_tokens"] is None
                and s["mode"] == "sheet"
                and s["fps"] == 1.0
                and s["model"] == "loaded-stub-model"
            ),
            detail=f"settings={s}",
        )

        # ---- model fallback when nothing is loaded ---------------------- #
        print("[9] model fallback with no loaded model ...")

        class EmptyStubHandler(StubHandler):
            """Stub variant with no models loaded."""

            loaded_models: ClassVar[list[str]] = []

        server2 = ThreadingHTTPServer(("127.0.0.1", 0), EmptyStubHandler)
        port2 = server2.server_address[1]
        threading.Thread(target=server2.serve_forever, daemon=True).start()
        out_json3 = tmp / "results_fallback.json"
        run(
            [
                sys.executable,
                str(SRC_DIR / "classify_curling.py"),
                str(run_dir),
                "--endpoint",
                f"http://127.0.0.1:{port2}/v1",
                "--mode",
                "frames",
                "--limit",
                "1",
                "--output",
                str(out_json3),
            ]
        )
        doc3 = json.loads(out_json3.read_text())
        check(
            "no loaded model -> default unsloth/Qwen3.8-27B-GGUF fallback",
            cond=(
                doc3["run"]["model"] == "unsloth/Qwen3.8-27B-GGUF"
                and "default" in doc3["run"]["model_source"]
            ),
            detail=(
                f"model={doc3['run']['model']} "
                f"source={doc3['run'].get('model_source')}"
            ),
        )
        server2.shutdown()

        # ---- [10] gpu_lb balancer: routing logic + stub end-to-end ---- #
        print("[10] gpu_lb balancer ...")
        models = local_gguf_models()
        check(
            "model picker scans the HF cache without crashing",
            cond=isinstance(models, list)
            and all("--" not in m for m in models),
            detail=str(models),
        )
        fake_cache = tmp / "hf_hub"
        snap = (
            fake_cache
            / "models--unsloth--Muse-Glimmer-1.5-30B-GGUF"
            / "snapshots"
            / "abc123"
        )
        snap.mkdir(parents=True)
        (snap / "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf").write_bytes(b"")
        (snap / "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf").write_bytes(b"")
        (snap / "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf").write_bytes(b"")
        (snap / "mtp-Muse-Glimmer-1.5-30B.gguf").write_bytes(b"")
        # a newer, half-fetched snapshot must not hide the older complete one
        partial = snap.parent / "fff000"
        partial.mkdir()
        (partial / "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf").write_bytes(b"")
        os.utime(snap, (100, 100))
        os.utime(partial, (200, 200))
        snap2 = (
            fake_cache
            / "models--unsloth--Qwen4-35B-A3B-GGUF"
            / "snapshots"
            / "def456"
        )
        (snap2 / "UD-Q6_K_XL").mkdir(parents=True)
        (snap2 / "MTP").mkdir()
        (snap2 / "mmproj-F16.gguf").write_bytes(b"")
        saved_cache = gpu_lb.HF_HUB_CACHE
        gpu_lb.HF_HUB_CACHE = fake_cache
        try:
            check(
                "variant detection reads the downloaded quant",
                cond=gpu_lb.local_variant("unsloth/Muse-Glimmer-1.5-30B-GGUF")
                == "UD-Q4_K_XL",
            )
            check(
                "quant-as-subdirectory repos resolve too",
                cond=gpu_lb.local_variant("unsloth/Qwen4-35B-A3B-GGUF")
                == "UD-Q6_K_XL",
            )
            check(
                "uncached repo has no variant",
                cond=gpu_lb.local_variant("unsloth/Not-Cached-GGUF") == "",
            )
        finally:
            gpu_lb.HF_HUB_CACHE = saved_cache
        bs = [
            Backend(gpu=0, port=1, ready=True, api_key="k"),
            Backend(gpu=1, port=2, ready=True, api_key="k"),
        ]
        bs[1].in_flight = 3
        lb = Balancer(bs, "least-loaded")
        check(
            "least-loaded routes to the idle replica",
            cond=lb.order()[0].gpu == 0,
        )
        bs[0].ready = False
        check(
            "dead replicas are excluded from routing",
            cond=[b.gpu for b in lb.order()] == [1],
        )
        bs[0].ready = True
        rr = Balancer(bs, "round-robin")
        picks = [rr.order()[0].gpu for _ in range(4)]
        check(
            "round-robin alternates replicas",
            cond=picks == [0, 1, 0, 1],
            detail=str(picks),
        )

        saved_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
        try:
            os.environ["CUDA_VISIBLE_DEVICES"] = "9"
            env_e = backend_env(argparse.Namespace(pin="env"), 1)
            check(
                "pin=env confines the replica to its own GPU",
                cond=env_e.get("CUDA_VISIBLE_DEVICES") == "1",
            )
            env_f = backend_env(argparse.Namespace(pin="gpu-flag"), 1)
            check(
                "pin=gpu-flag drops an inherited CUDA_VISIBLE_DEVICES",
                cond="CUDA_VISIBLE_DEVICES" not in env_f,
            )
        finally:
            if saved_cvd is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = saved_cvd

        ns = argparse.Namespace(
            model="m",
            variant="v",
            unsloth="/x/unsloth",
            parallel=2,
            max_seq_length=8192,
            gpu_memory_mode="auto",
            pin="gpu-flag",
            disable_tools=False,
            extra=[],
            mmproj_offload=True,
            speculative_type="auto",
        )
        cmd = build_command(ns, 1, 8888)
        check(
            "gpu-flag pin passes --gpus, model:variant, mmproj offload",
            cond="--gpus" in cmd
            and "m:v" in cmd
            and "--mmproj-offload" in cmd,
            detail=" ".join(cmd),
        )
        ns.mmproj_offload = False
        check(
            "mmproj offload can be turned off",
            cond="--mmproj-offload" not in build_command(ns, 1, 8888),
        )
        ns.speculative_type = "dflash"
        check(
            "forced speculative type reaches the replica command",
            cond="--speculative-type" in build_command(ns, 1, 8888),
        )
        ns.speculative_type = "auto"
        check(
            "auto speculative type is not forwarded",
            cond="--speculative-type" not in build_command(ns, 1, 8888),
        )
        busy = socket.socket()
        busy.bind(("127.0.0.1", 0))
        busy.listen(1)
        busy_port = busy.getsockname()[1]
        try:
            check(
                "port_free detects a listening port",
                cond=not port_free(busy_port),
            )
        finally:
            busy.close()

        def _free_port() -> int:
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                return s.getsockname()[1]

        def _get(url: str) -> tuple[int, bytes]:
            # localhost stub URL by construction
            with urllib.request.urlopen(url, timeout=30) as r:  # noqa: S310
                return r.status, r.read()

        def _post(url: str, payload: dict) -> tuple[int, bytes]:
            req = urllib.request.Request(  # noqa: S310
                url,
                data=json.dumps(payload).encode(),
                headers={"content-type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=30) as r:  # noqa: S310
                return r.status, r.read()

        lb_port = _free_port()
        base_port = _free_port()
        proc = subprocess.Popen(
            [
                sys.executable,
                str(SRC_DIR / "gpu_lb.py"),
                "--fake",
                "--model",
                "stub/model",
                "--port",
                str(lb_port),
                "--base-port",
                str(base_port),
                "--log-dir",
                str(tmp / "lb_logs"),
                "--quiet",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
            cwd=PROJECT_ROOT,
        )
        try:
            base = f"http://127.0.0.1:{lb_port}"
            deadline = time.time() + 60
            up = False
            while time.time() < deadline:
                with contextlib.suppress(OSError, ValueError):
                    code, body = _get(f"{base}/health")
                    if code == 200 and json.loads(body)["ready_backends"] == 2:
                        up = True
                        break
                time.sleep(0.5)
            check("stub balancer comes up with 2 replicas", cond=up)

            code, body = _post(
                f"{base}/v1/chat/completions",
                {"model": "m", "messages": [{"role": "user", "c": 1}]},
            )
            content = json.loads(body)["choices"][0]["message"]["content"]
            check(
                "non-stream chat completion passes through",
                cond=code == 200 and content.startswith("hello from gpu"),
                detail=f"{code} {content!r}",
            )
            code, body = _post(
                f"{base}/v1/chat/completions",
                {
                    "model": "m",
                    "messages": [{"role": "user", "c": 1}],
                    "stream": True,
                },
            )
            check(
                "stream chat completion passes through as SSE",
                cond=(
                    code == 200
                    and body.count(b"data: {") == 3
                    and b"[DONE]" in body
                ),
                detail=body[:120].decode(errors="replace"),
            )
            code, body = _get(f"{base}/")
            check(
                "status page renders",
                cond=code == 200 and b"load balancer" in body,
            )
            code, body = _get(f"{base}/v1/models")
            check(
                "balancer /v1/models lists the model (GUI Refresh path)",
                cond=code == 200
                and any(
                    m.get("id") == "stub/model"
                    for m in json.loads(body)["data"]
                ),
                detail=body[:120].decode(errors="replace"),
            )
            for _ in range(6):
                _post(
                    f"{base}/v1/chat/completions",
                    {"model": "m", "messages": [{"role": "user", "c": 1}]},
                )
            _, body = _get(f"{base}/health")
            backs = json.loads(body)["backends"]
            check(
                "least-loaded spreads traffic over both replicas",
                cond=all(b["served"] >= 1 for b in backs),
                detail=str([b["served"] for b in backs]),
            )
            check(
                "in-flight returns to zero after traffic (no leak)",
                cond=all(b["in_flight"] == 0 for b in backs),
                detail=str([b["in_flight"] for b in backs]),
            )
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()

        server.shutdown()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"\nALL {len(PASS)} CHECKS PASSED")


if __name__ == "__main__":
    main()
