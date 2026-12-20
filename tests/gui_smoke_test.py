#!/usr/bin/env python3
"""Offline smoke test for the GUI (app/).

Never loads a local ML model and never contacts the real inference endpoint:
the batch worker runs against an in-process stub OpenAI-compatible server.
The Qt platform is forced to offscreen, so no display is needed.

Run from anywhere:
    python tests/gui_smoke_test.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar
from unittest import mock


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QPushButton, QTabWidget  # noqa: E402

import classify_curling as cc  # noqa: E402
from app import batch as batch_mod  # noqa: E402
from app import tabs_analyze as analyze_mod  # noqa: E402
from app.batch import (  # noqa: E402
    BatchState,
    BatchWorker,
    PreprocessWorker,
    clip_key,
    compute_metrics,
    effective_verdict,
    format_metrics,
    latest_results_map,
    list_batches,
    load_batch,
    load_labels,
    load_overrides,
    read_run_info,
    save_labels,
    save_overrides,
)
from app.main import MainWindow, _pin_cuda_gpu  # noqa: E402
from app.widgets import VideoPlayerWidget  # noqa: E402
from vp_common import FFMPEG  # noqa: E402


if TYPE_CHECKING:
    from PySide6.QtGui import QPixmap


PASS: list[str] = []


class CheckError(AssertionError):
    """A named GUI smoke-test check failed."""


ERR_CHECK_FAILED = "FAILED: {name} {detail}"


def check(name: str, *, cond: bool, detail: str = "") -> None:
    """Record a passing check; raise CheckError on the first failure."""
    if not cond:
        msg = ERR_CHECK_FAILED.format(name=name, detail=detail)
        raise CheckError(msg)
    PASS.append(name)
    print(f"  ok  {name}")


# --------------------------------------------------------------------------- #
# Stub OpenAI-compatible server (frames only; optional per-request delay).
# --------------------------------------------------------------------------- #


class StubHandler(BaseHTTPRequestHandler):
    """Stub OpenAI server (frames only; optional per-request delay)."""

    request_count: ClassVar[int] = 0
    loaded_models: ClassVar[list[str]] = ["loaded-stub-model"]
    delay: ClassVar[float] = 0.0
    fail_times: ClassVar[int] = 0  # first N POSTs answer 503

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
        """Answer chat completions with a fixed yes-throw judgment."""
        # drain the request body (required for correct keep-alive handling)
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        type(self).request_count += 1
        if type(self).request_count <= type(self).fail_times:
            self._send(503, {"error": {"message": "stub: high demand"}})
            return
        if type(self).delay:
            time.sleep(type(self).delay)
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
                        "message": {"role": "assistant", "content": answer},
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


class GeminiStubHandler(BaseHTTPRequestHandler):
    """Stub Gemini v1beta server (generateContent + /models).

    Answers every generateContent call with a fixed yes-throw JSON verdict in
    Gemini's response shape, and records whether the x-goog-api-key header was
    seen so the test can prove the Gemini path (not OpenAI) was taken.
    """

    request_count: ClassVar[int] = 0
    saw_api_key: ClassVar[bool] = False
    models: ClassVar[list[str]] = ["gemini-stub-flash"]

    def do_GET(self) -> None:
        """Serve /v1beta/models; everything else is a 404."""
        if self.path.startswith("/v1beta/models"):
            data = {
                "models": [{"name": f"models/{m}"} for m in type(self).models]
            }
            self._send(200, data)
            return
        self._send(404, {"error": "not found"})

    def do_POST(self) -> None:
        """Answer generateContent with a fixed yes-throw judgment."""
        # drain the request body (required for correct keep-alive handling)
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        type(self).request_count += 1
        if self.headers.get("x-goog-api-key"):
            type(self).saw_api_key = True
        answer = json.dumps(
            {
                "is_curling_throw": True,
                "confidence": 0.91,
                "reason": "stub: throw visible",
                "description": "stub clip",
            }
        )
        self._send(
            200,
            {
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [{"text": answer}],
                        },
                        "finishReason": "STOP",
                        "index": 0,
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 1234,
                    "candidatesTokenCount": 56,
                    "totalTokenCount": 1290,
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


def make_stub(
    handler: type[BaseHTTPRequestHandler] = StubHandler,
) -> tuple[ThreadingHTTPServer, int]:
    """Start a stub server on a random port; return (server, port)."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, server.server_address[1]


def main() -> None:
    """Run the GUI smoke test offscreen (no display, no ML model)."""
    app = QApplication.instance() or QApplication(sys.argv)

    # ---- GPU pinning (CUDA_VISIBLE_DEVICES from .env / shell) ------ #
    # Pure env-var logic — no CUDA context is created, so this never
    # touches VRAM.
    print("[gpu] CUDA_VISIBLE_DEVICES pinning ...")
    _saved_gpu = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / ".env").write_text("CUDA_VISIBLE_DEVICES=2\n")
            _pin_cuda_gpu(Path(d) / ".env")
        check(
            "gpu pin reads .env when shell unset",
            cond=os.environ.get("CUDA_VISIBLE_DEVICES") == "2",
            detail=f"got {os.environ.get('CUDA_VISIBLE_DEVICES')}",
        )
        os.environ["CUDA_VISIBLE_DEVICES"] = "7"  # shell export wins over .env
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / ".env").write_text("CUDA_VISIBLE_DEVICES=3\n")
            _pin_cuda_gpu(Path(d) / ".env")
        check(
            "gpu pin: shell export wins over .env",
            cond=os.environ.get("CUDA_VISIBLE_DEVICES") == "7",
            detail=f"got {os.environ.get('CUDA_VISIBLE_DEVICES')}",
        )
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / ".env").write_text("OPENAI_API_KEY=x\n")
            _pin_cuda_gpu(Path(d) / ".env")
        check(
            "gpu pin leaves env unset when no value",
            cond=os.environ.get("CUDA_VISIBLE_DEVICES") is None,
            detail=f"got {os.environ.get('CUDA_VISIBLE_DEVICES')}",
        )
    finally:
        if _saved_gpu is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = _saved_gpu

    tmp = Path(tempfile.mkdtemp(prefix="vp_gui_smoke_"))
    print(f"temp dir: {tmp}\n")
    try:
        # ---- synthetic 12s source video ------------------------------ #
        print("[1] generating synthetic 12s video ...")
        src = tmp / "source.mp4"
        subprocess.run(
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
            ],
            check=True,
        )

        # ---- PreprocessWorker end-to-end (ffmpeg, no model) ------ #
        print("[2] PreprocessWorker: split + frames ...")
        pw = PreprocessWorker(src, 5.0, 4.0, 4, tmp)
        logs: list[str] = []
        pw_failures: list[str] = []
        pw.log.connect(logs.append)
        pw.failed.connect(pw_failures.append)
        pw.run()  # run synchronously (no event loop needed)
        check(
            "preprocess worker did not fail",
            cond=not pw_failures,
            detail=f"{pw_failures}",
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
        frame_counts = [len(list(c.parent.glob("frame_*.jpg"))) for c in clips]
        check(
            "frames extracted per clip",
            cond=all(n > 0 for n in frame_counts),
            detail=f"{frame_counts}",
        )
        info = read_run_info(run_dir)
        check(
            "run_info.json written (source + clip length)",
            cond=(
                info is not None
                and info["clip_length"] == 5.0
                and Path(info["source_video"]).name == "source.mp4"
            ),
            detail=f"info={info}",
        )

        # ---- BatchState round-trip + resume semantics -------------- #
        print("[3] BatchState persistence ...")
        settings = {
            "endpoint": "http://127.0.0.1:9/v1",
            "model": "stub-model",
            "api_key": None,
            "mode": "frames",
            "fps": 1.0,
            "jpeg_q": 4,
            "temperature": None,
            "max_tokens": 0,
            "thinking": "on",
            "extra_body": None,
            "concurrency": 1,
            "timeout": 30.0,
            "retries": 1,
            "system_prompt": str(
                SRC_DIR / "prompts" / "scenedetect_throws.md"
            ),
        }
        state = BatchState("test_batch", run_dir, settings, clips)
        state.save()
        loaded = load_batch(run_dir, "test_batch")
        check(
            "state round-trip",
            cond=(
                loaded.id == "test_batch"
                and len(loaded.clips) == 3
                and loaded.settings["thinking"] == "on"
                and loaded.status == "running"
            ),
        )
        check("all clips pending at first", cond=len(loaded.pending()) == 3)
        # simulate: clip_000 done, clip_001 errored -> only clip_001 +
        # clip_002 pending
        for c in clips:
            if clip_key(c) == "clip_000":
                loaded.results[clip_key(c)] = {
                    "clip": str(c),
                    "is_curling_throw": True,
                    "confidence": 0.9,
                    "error": None,
                }
            elif clip_key(c) == "clip_001":
                loaded.results[clip_key(c)] = {
                    "clip": str(c),
                    "is_curling_throw": None,
                    "confidence": None,
                    "error": "boom",
                }
        loaded.save()
        reloaded = load_batch(run_dir, "test_batch")
        pending_keys = sorted(clip_key(c) for c in reloaded.pending())
        check(
            "resume skips done, retries errored",
            cond=pending_keys == ["clip_001", "clip_002"],
            detail=f"pending={pending_keys}",
        )
        check(
            "list_batches finds it",
            cond=any(b["id"] == "test_batch" for b in list_batches(run_dir)),
        )

        # ---- labels / overrides helpers ------------------------------ #
        print("[4] labels + overrides ...")
        save_labels(run_dir, {"clip_000": True, "clip_001": False})
        check(
            "labels store throws only",
            cond=load_labels(run_dir) == {"clip_000": True},
        )
        ov = {"clip_002": {"verdict": True, "updated_at": "t"}}
        save_overrides(run_dir, ov)
        check("overrides round-trip", cond=load_overrides(run_dir) == ov)
        rec_yes = {"is_curling_throw": True}
        rec_no = {"is_curling_throw": False}
        eff_ovr_in = effective_verdict(
            rec_no, {"clip_002": {"verdict": True}}, "clip_002"
        )
        eff_ovr_out = effective_verdict(
            rec_yes, {"clip_002": {"verdict": False}}, "clip_002"
        )
        check(
            "effective: override beats model",
            cond=(
                effective_verdict(rec_yes, ov, "clip_002") is True
                and eff_ovr_in is True
                and eff_ovr_out is False
            ),
        )
        check(
            "effective: model without override",
            cond=(
                effective_verdict(rec_no, ov, "clip_003") is False
                and effective_verdict(None, ov, "clip_009") is None
            ),
        )

        # per-batch overrides: each batch keeps its own file, isolated from
        # the run-level one and from other batches
        ov_a = {"clip_000": {"verdict": False, "updated_at": "t"}}
        ov_b = {"clip_001": {"verdict": True, "updated_at": "t"}}
        save_overrides(run_dir, ov_a, "batchA")
        save_overrides(run_dir, ov_b, "batchB")
        check(
            "per-batch overrides are isolated per batch",
            cond=(
                load_overrides(run_dir, "batchA") == ov_a
                and load_overrides(run_dir, "batchB") == ov_b
            ),
        )
        check(
            "unknown batch has no overrides",
            cond=load_overrides(run_dir, "no-such-batch") == {},
        )
        # while the run-level file is non-empty it wins a no-batch read
        check(
            "no-batch read prefers run-level overrides when present",
            cond=load_overrides(run_dir) == ov,
            detail=f"{load_overrides(run_dir)}",
        )

        # ---- metrics (recall vs labels, precision vs labels) -------- #
        print("[4b] compute_metrics ...")
        verdicts = {"a": True, "b": True, "c": False, "d": None}
        # labeled throws: a (model yes), c (model no); b is model-yes
        # WITHOUT a throw label -> false positive
        labels = {"a": True, "c": True}
        m = compute_metrics(verdicts, labels)
        check(
            "recall = labeled throws model also said yes / all labeled",
            cond=m["recall_num"] == 1 and m["recall_den"] == 2,
            detail=f"m={m}",
        )
        # precision = model-yes with a throw label / ALL model-yes: b is
        # unlabeled so it counts against precision (the missed labeled
        # throw c only affects recall)
        check(
            "precision = labeled model-yes / all model-yes",
            cond=m["prec_num"] == 1 and m["prec_den"] == 2,
            detail=f"m={m}",
        )
        fmt = format_metrics(m)
        check(
            "format_metrics renders both",
            cond=("precision 1/2 (50%)" in fmt and "recall 1/2 (50%)" in fmt),
            detail=fmt,
        )
        check(
            "undefined metrics render dashes",
            cond="—" in format_metrics(compute_metrics({}, {})),
        )
        # partial-batch semantics: labeled throws without a record are
        # pending, not misses
        m2 = compute_metrics({"a": True}, {"a": True, "z": True})
        check(
            "unclassified labeled throws are pending, not misses",
            cond=(
                m2["recall_num"] == 1
                and m2["recall_den"] == 1
                and m2["recall_pending"] == 1
            ),
            detail=f"m={m2}",
        )
        check(
            "format shows the pending count",
            cond="recall 1/1 (100%), 1 pending" in format_metrics(m2),
            detail=format_metrics(m2),
        )
        empty_pending = compute_metrics({}, {"z": True})
        check(
            "all-pending recall renders a dash + pending",
            cond="recall — (1 pending)" in format_metrics(empty_pending),
            detail=format_metrics(empty_pending),
        )

        # ---- BatchWorker vs stub server: full run -------------------- #
        print("[5] BatchWorker full run (stub server) ...")
        StubHandler.request_count = 0
        server, port = make_stub()
        ep = f"http://127.0.0.1:{port}/v1"
        st = BatchState(
            "full_run", run_dir, {**settings, "endpoint": ep}, clips
        )
        w = BatchWorker(st)
        w.run()  # synchronous
        check("batch done", cond=st.status == "done")
        check(
            "3 results stored",
            cond=(
                len(st.results) == 3
                and all(
                    r["is_curling_throw"] is True for r in st.results.values()
                )
            ),
        )
        finals = list(run_dir.glob("results_*.json"))
        check(
            "CLI-format results JSON written",
            cond=len(finals) == 1,
            detail=f"{finals}",
        )
        doc = json.loads(finals[0].read_text()) if finals else {}
        check(
            "results metadata matches CLI shape",
            cond=(
                doc.get("run", {}).get("n_yes") == 3
                and doc["run"]["model"] == "stub-model"
                and len(doc.get("results", [])) == 3
            ),
            detail=f"run={doc.get('run')}",
        )

        # ---- auto model detection ------------------------------------ #
        print("[6] BatchWorker auto model (loaded from server) ...")
        st2 = BatchState(
            "auto_run",
            run_dir,
            {**settings, "endpoint": ep, "model": None},
            clips[:1],
        )
        w2 = BatchWorker(st2)
        w2.run()
        model_info = {k: st2.settings[k] for k in ("model", "model_source")}
        check(
            "loaded model detected and stored",
            cond=(
                st2.settings["model"] == "loaded-stub-model"
                and "loaded from server"
                in st2.settings.get("model_source", "")
            ),
            detail=f"settings={model_info}",
        )

        # ---- resume skips completed clips ---------------------------- #
        print("[7] BatchWorker resume (skips done, retries errored) ...")
        StubHandler.request_count = 0
        st3 = load_batch(
            run_dir, "test_batch"
        )  # clip_000 done, clip_001 errored
        st3.settings["endpoint"] = ep
        w3 = BatchWorker(st3)
        w3.run()
        check(
            "resume sent only the 2 pending clips",
            cond=StubHandler.request_count == 2,
            detail=f"requests={StubHandler.request_count}",
        )
        check(
            "resume finished batch",
            cond=st3.status == "done" and len(st3.pending()) == 0,
        )

        # ---- transient 5xx must not leave clips unclassified --------- #
        print("[7b] Retry pass re-classifies transiently failed clips ...")
        StubHandler.request_count = 0
        StubHandler.fail_times = 1
        batch_mod.RETRY_PASS_SECONDS = 0.2  # keep the pass wait short
        st5 = BatchState(
            "retry_run", run_dir, {**settings, "endpoint": ep}, clips
        )
        w5 = BatchWorker(st5)
        w5.run()  # synchronous
        StubHandler.fail_times = 0
        batch_mod.RETRY_PASS_SECONDS = 60.0
        check(
            "transient 503 retried in a pass, not skipped",
            cond=(
                st5.status == "done"
                and len(st5.pending()) == 0
                and all(r["error"] is None for r in st5.results.values())
            ),
            detail=f"status={st5.status} results={st5.results}",
        )
        check(
            "failed clip re-sent once more",
            cond=StubHandler.request_count == 4,
            detail=f"requests={StubHandler.request_count}",
        )
        check(
            "elapsed time banked and persisted",
            cond=(
                st5.elapsed_s > 0
                and load_batch(run_dir, "retry_run").elapsed_s > 0
            ),
            detail=f"elapsed={st5.elapsed_s}",
        )

        # ---- pause / resume of a live worker ------------------------- #
        print("[8] BatchWorker pause/resume (live thread) ...")
        StubHandler.delay = 0.8
        st4 = BatchState(
            "pause_run", run_dir, {**settings, "endpoint": ep}, clips
        )
        w4 = BatchWorker(st4)
        w4.start()
        time.sleep(
            1.0
        )  # clip_000 done (~0.8s), clip_001 in flight, rest pending
        w4.pause()
        time.sleep(1.5)  # let the in-flight request drain (done by ~1.6s)
        check(
            "pause saved partial state",
            cond=st4.status == "paused" and len(st4.results) == 2,
            detail=f"status={st4.status} results={list(st4.results)}",
        )
        w4.resume()
        deadline = time.time() + 30
        while w4.isRunning() and time.time() < deadline:
            time.sleep(0.2)
        check(
            "resume finished the batch",
            cond=st4.status == "done" and len(st4.results) == 3,
            detail=f"status={st4.status} results={len(st4.results)}",
        )
        StubHandler.delay = 0.0
        server.shutdown()

        # ---- BatchWorker vs Gemini stub: backend dispatch ------------ #
        # Isolated run dir (tiny frame-only clips) so this batch's newer
        # results can't displace the main run_dir's fixtures for the later
        # browse/Watch checks.
        print("[8b] BatchWorker Gemini backend (stub server) ...")
        gdir = tmp / "gemini_run"
        for i in range(3):
            cd = gdir / f"clip_{i:03d}"
            cd.mkdir(parents=True)
            for fname in ("frame_0001.jpg", "frame_0002.jpg"):
                (cd / fname).write_bytes(b"\xff\xd8\xff\xdb")
        gclips = sorted(gdir.glob("clip_*"))
        GeminiStubHandler.request_count = 0
        GeminiStubHandler.saw_api_key = False
        gserver, gport = make_stub(GeminiStubHandler)
        gep = f"http://127.0.0.1:{gport}/v1beta"
        gst = BatchState(
            "gemini_run",
            gdir,
            {
                **settings,
                "backend": "gemini",
                "endpoint": gep,
                "model": "gemini-stub-flash",
                "api_key": "test-gemini-key",
            },
            gclips,
        )
        gw = BatchWorker(gst)
        gw.run()  # synchronous
        check(
            "gemini batch done",
            cond=gst.status == "done",
            detail=f"status={gst.status}",
        )
        check(
            "gemini results parsed (all yes)",
            cond=(
                len(gst.results) == 3
                and all(
                    r["is_curling_throw"] is True for r in gst.results.values()
                )
            ),
        )
        check(
            "gemini stub received x-goog-api-key",
            cond=GeminiStubHandler.saw_api_key,
        )
        check(
            "gemini sent one request per clip",
            cond=GeminiStubHandler.request_count == 3,
            detail=f"requests={GeminiStubHandler.request_count}",
        )

        # ---- paid-plan env var lifts the client-side limiter ---------- #
        print("[8c] Gemini paid mode (GEMINI_PAID env) ...")
        check(
            "free mode enforces the RPM limiter by default",
            cond=cc.gemini_limiter() is not None,
        )
        os.environ["GEMINI_PAID"] = "1"
        check(
            "paid mode drops the limiter (concurrency free)",
            cond=cc.gemini_limiter() is None,
        )
        os.environ.pop("GEMINI_PAID", None)
        check(
            "limiter returns when paid mode off",
            cond=cc.gemini_limiter() is not None,
        )
        gfinals = list(gdir.glob("results_*.json"))
        check(
            "gemini results JSON written with model name",
            cond=(
                len(gfinals) == 1 and "gemini-stub-flash" in gfinals[0].name
            ),
            detail=f"{gfinals}",
        )
        gdoc = json.loads(gfinals[0].read_text()) if gfinals else {}
        check(
            "gemini run metadata records backend",
            cond=gdoc.get("run", {}).get("backend") == "gemini",
            detail=f"backend={gdoc.get('run', {}).get('backend')}",
        )
        gserver.shutdown()

        # ---- latest_results_map source selection --------------------- #
        print("[9] latest_results_map ...")
        source, rmap = latest_results_map(run_dir)
        check(
            "results map keyed by clip folder",
            cond=set(rmap) >= {"clip_000", "clip_001", "clip_002"},
            detail=f"keys={sorted(rmap)}",
        )
        check(
            "newest source wins (batch state or results file)",
            cond=source is not None,
            detail=f"{source}",
        )

        # ---- GUI construction + browse pane labeling ----------------- #
        print("[10] MainWindow offscreen ...")
        win = MainWindow()
        analyze = win.analyze_tab
        cmd = analyze_mod.build_balancer_command("m", "0,1", 32768, 8123)
        check(
            "balancer command targets gpu_lb.py with the picked values",
            cond=analyze_mod.GPU_LB_SCRIPT.is_file()
            and cmd[1] == str(analyze_mod.GPU_LB_SCRIPT)
            and cmd[2:]
            == [
                "--model",
                "m",
                "--gpus",
                "0,1",
                "--max-seq-length",
                "32768",
                "--port",
                "8123",
            ],
            detail=" ".join(cmd),
        )
        dlg = analyze_mod._BalancerDialog()
        check(
            "balancer dialog defaults (0,1 / 32768 / :8000)",
            cond=dlg.values() == ("", "0,1", 32768, 8000),
            detail=str(dlg.values()),
        )
        check(
            "analyze tab has a Start balancer button",
            cond=any(
                b.text() == "Start balancer"
                for b in analyze.findChildren(QPushButton)
            ),
        )
        analyze.set_run_dir_text(str(run_dir))
        check(
            "analyze tab lists clips",
            cond=analyze.clip_list.topLevelItemCount() == 3,
            detail=f"n={analyze.clip_list.topLevelItemCount()}",
        )
        pane = analyze.browse_pane
        check(
            "browse pane lists clips",
            cond=pane.clip_list.topLevelItemCount() == 3,
        )

        # model column is filled by ResultsLoader off the GUI thread — spin
        # events
        deadline = time.time() + 15
        while not pane._results and time.time() < deadline:
            app.processEvents()
            time.sleep(0.05)
        pane.wait_loader()
        app.processEvents()
        model_texts = []
        for r in range(pane.clip_list.topLevelItemCount()):
            row = pane.clip_list.topLevelItem(r)
            if row is not None:
                model_texts.append(row.text(1))
        check(
            "model column updated asynchronously",
            cond=all("YES 0.93" in t for t in model_texts),
            detail=f"texts={model_texts}",
        )

        # select clip_000 and label it as a throw
        item = pane.clip_list.topLevelItem(0)
        assert item is not None  # the clip list was verified above
        pane.clip_list.setCurrentItem(item)
        pane._set_label(on=True)
        check(
            "browse labeling persisted",
            cond=load_labels(run_dir).get("clip_000") is True,
        )
        # all 3 clips are model-yes here; only clip_000 carries a throw
        # label, so the two unlabeled model-yes clips are false positives:
        # precision 1/3, recall 1/1
        check(
            "browse pane shows recall/precision",
            cond=(
                "recall 1/1" in pane.stats_label.text()
                and "precision 1/3" in pane.stats_label.text()
            ),
            detail=pane.stats_label.text(),
        )
        pane._set_label(on=None)  # toggle back off
        check(
            "label toggle-off persisted",
            cond="clip_000" not in load_labels(run_dir),
        )
        check(
            "recall undefined again with no labels",
            cond="no labels yet" in pane.stats_label.text(),
            detail=pane.stats_label.text(),
        )

        # ---- cross-session resume via UI (Resume regression) ----- #
        print("[10b] Resume selected for a paused batch row ...")
        server2, port2 = make_stub()
        ep2 = f"http://127.0.0.1:{port2}/v1"
        st6 = BatchState(
            "resume_ui", run_dir, {**settings, "endpoint": ep2}, clips
        )
        st6.results["clip_000"] = {
            "clip": str(clips[0]),
            "is_curling_throw": True,
            "confidence": 0.9,
            "error": None,
        }
        st6.status = "paused"  # as left behind by a previous session
        st6.save()
        analyze._refresh_batches()

        # regression (the "recall 1/12" bug): a fresh partial batch + labels
        # from an earlier review — labeled throws not classified yet must be
        # pending, not misses
        item = pane.clip_list.topLevelItem(2)
        assert item is not None  # the clip list was verified above
        pane.clip_list.setCurrentItem(item)  # clip_002
        pane._set_label(on=True)
        pane.refresh_results(force=True)
        deadline = time.time() + 15
        while (
            "resume_ui" not in (pane._source or "") and time.time() < deadline
        ):
            app.processEvents()
            time.sleep(0.05)
        pane.wait_loader()
        app.processEvents()
        check(
            "partial batch: unclassified labeled throws are pending, "
            "not misses",
            cond="recall — (1 pending)" in pane.stats_label.text(),
            detail=pane.stats_label.text(),
        )
        pane._set_label(on=False)  # restore: no labels for the later sections

        rows: dict[str, int] = {}
        for r in range(analyze.batch_table.rowCount()):
            it0 = analyze.batch_table.item(r, 0)
            if it0 is not None:
                rows[it0.text()] = r
        check(
            "batch table lists the paused batch",
            cond="resume_ui" in rows,
            detail=f"{rows}",
        )
        analyze.batch_table.selectRow(rows["resume_ui"])
        app.processEvents()
        check(
            "Resume enabled for selected paused batch (no live worker)",
            cond=(
                analyze.resume_btn.isEnabled()
                and not analyze.pause_btn.isEnabled()
            ),
        )
        analyze.batch_table.selectRow(rows["full_run"])  # a done batch
        app.processEvents()
        check(
            "Resume disabled for a done batch",
            cond=not analyze.resume_btn.isEnabled(),
        )

        # a done batch still holding errored clips stays resumable, so one
        # transient 503 never costs a full re-run
        full = load_batch(run_dir, "full_run")
        first_key = clip_key(Path(full.clips[0]))
        full.results[first_key]["error"] = "HTTP 503: stub"
        full.save()
        analyze._refresh_batches()
        rows = {}
        for r in range(analyze.batch_table.rowCount()):
            it0 = analyze.batch_table.item(r, 0)
            if it0 is not None:
                rows[it0.text()] = r
        analyze.batch_table.selectRow(rows["full_run"])
        app.processEvents()
        check(
            "Resume enabled for a done batch with errored clips",
            cond=analyze.resume_btn.isEnabled(),
        )
        full.results[first_key]["error"] = None
        full.save()
        analyze._refresh_batches()
        rows = {}
        for r in range(analyze.batch_table.rowCount()):
            it0 = analyze.batch_table.item(r, 0)
            if it0 is not None:
                rows[it0.text()] = r

        # clicking Resume starts a fresh worker that finishes the 2 pending
        # clips
        analyze.batch_table.selectRow(rows["resume_ui"])
        app.processEvents()
        analyze.resume_btn.click()
        # the row flips to "running" synchronously on resume (was stuck on
        # "paused")
        rows_now: dict[str, int] = {}
        for r in range(analyze.batch_table.rowCount()):
            it0 = analyze.batch_table.item(r, 0)
            if it0 is not None:
                rows_now[it0.text()] = r
        status_cell = analyze.batch_table.item(rows_now["resume_ui"], 1)
        status_text0 = status_cell.text() if status_cell else ""
        check(
            "resumed batch row shows 'running' immediately",
            cond=status_text0 == "running",
            detail=f"status={status_text0}",
        )
        deadline = time.time() + 30
        while analyze.active_worker() is not None and time.time() < deadline:
            app.processEvents()
            time.sleep(0.05)
        st6b = load_batch(run_dir, "resume_ui")
        check(
            "cross-session resume completed the batch",
            cond=(
                st6b.status == "done"
                and len(st6b.results) == 3
                and all(
                    r["is_curling_throw"] is True
                    for r in st6b.results.values()
                )
            ),
            detail=f"status={st6b.status} n={len(st6b.results)}",
        )
        # wait for batch_finished to be processed: the row must end up "done"
        # (the resume button is already disabled while the worker runs, so it
        # can't be used as the completion signal)
        deadline = time.time() + 15
        status_text = None
        while time.time() < deadline:
            app.processEvents()
            time.sleep(0.05)
            for r in range(analyze.batch_table.rowCount()):
                it0 = analyze.batch_table.item(r, 0)
                if it0 is not None and it0.text() == "resume_ui":
                    it1 = analyze.batch_table.item(r, 1)
                    status_text = it1.text() if it1 else None
                    break
            if status_text == "done":
                break
        check(
            "finished batch row shows 'done'",
            cond=status_text == "done",
            detail=f"status={status_text}",
        )
        check(
            "Resume greyed out again after finish",
            cond=not analyze.resume_btn.isEnabled(),
        )
        server2.shutdown()

        # ---- live pause flips the running row to 'paused' ---------- #
        print("[10d] Live pause updates the batch row status ...")
        server3, port3 = make_stub()
        ep3 = f"http://127.0.0.1:{port3}/v1"
        StubHandler.delay = 1.5
        st_pause = BatchState(
            "pause_ui", run_dir, {**settings, "endpoint": ep3}, clips
        )
        st_pause.save()  # _run_worker skips save (status already "running")
        analyze._run_worker(st_pause)
        app.processEvents()
        time.sleep(0.6)  # let it start; clip_000 in flight (~1.5s each)
        app.processEvents()

        def _row_status(batch_id: str) -> str | None:
            for r in range(analyze.batch_table.rowCount()):
                it0 = analyze.batch_table.item(r, 0)
                if it0 is not None and it0.text() == batch_id:
                    it1 = analyze.batch_table.item(r, 1)
                    return it1.text() if it1 else None
            return None

        check(
            "running row shows 'running' before pause",
            cond=_row_status("pause_ui") == "running",
            detail=f"status={_row_status('pause_ui')}",
        )
        analyze._pause()
        deadline = time.time() + 20
        while time.time() < deadline:
            app.processEvents()
            time.sleep(0.05)
            if _row_status("pause_ui") == "paused":
                break
        check(
            "live pause flips the row to 'paused'",
            cond=_row_status("pause_ui") == "paused",
            detail=f"status={_row_status('pause_ui')}",
        )
        # resume and let it finish so later sections see a clean state
        worker = analyze._worker
        assert worker is not None  # the pause_ui worker we just started
        worker.resume()
        deadline = time.time() + 30
        while analyze.active_worker() is not None and time.time() < deadline:
            app.processEvents()
            time.sleep(0.05)
        check(
            "resumed pause_ui batch finished",
            cond=load_batch(run_dir, "pause_ui").status == "done",
            detail=f"status={load_batch(run_dir, 'pause_ui').status}",
        )
        StubHandler.delay = 0.0
        server3.shutdown()

        # ---- frame view updates on click (stale QLabel regression) -- #
        # _FrameView has no paintEvent of its own; if set_pixmap only stored
        # the pixmap without pushing it to the QLabel, clicks would keep
        # showing whatever a window resize last painted (a frame from another
        # clip).
        print("[10c] FrameStrip click -> enlarged frame ...")

        def _pm_sig(pm: QPixmap) -> bytes:
            p = tmp / "frame_sig.png"
            pm.save(str(p))
            return p.read_bytes()

        item = pane.clip_list.topLevelItem(0)
        assert item is not None  # the clip list was verified above
        pane.clip_list.setCurrentItem(item)  # clip_000
        app.processEvents()
        n_frames = len(list(clips[0].parent.glob("frame_*.jpg")))
        check(
            "clip_000 has >= 2 frames",
            cond=n_frames >= 2,
            detail=f"n={n_frames}",
        )
        fv = pane.frame_view
        # give the (hidden) stacked page a size to scale into
        fv.resize(480, 270)
        app.processEvents()
        pane._show_frame(0)
        pm0 = fv.pixmap()
        check(
            "click pushes a frame to the enlarged view immediately",
            cond=pm0 is not None and not pm0.isNull(),
        )
        sig0 = _pm_sig(pm0) if pm0 is not None else b""
        pane._show_frame(1)
        app.processEvents()
        pm1 = fv.pixmap()
        sig1 = _pm_sig(pm1) if pm1 is not None else b""
        check(
            "clicking another frame updates the view without a resize",
            cond=pm1 is not None and not pm1.isNull() and sig1 != sig0,
            detail="enlarged frame did not change",
        )

        # ---- Watch tab: markers, throws, overrides ------------------- #
        print("[11] Watch tab ...")
        watch = win.watch_tab
        save_overrides(run_dir, {})  # clear the override left by section [4]
        # a frame-only set manifest so c_NNN results can be placed on the
        # timeline: windows start at (49-1)/4 s = 12 s and (61-1)/4 s = 15 s
        set_dir = run_dir / "cut_clips_final"
        set_dir.mkdir(parents=True, exist_ok=True)
        (set_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "config": {"fps": 4},
                    "windows": [
                        {
                            "clip": "c_001",
                            "source_frames": list(range(49, 86, 4)),
                        },
                        {
                            "clip": "c_002",
                            "source_frames": list(range(61, 98, 4)),
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
        # two batches: one over the original video clips (2 yes, 1 no), one
        # over the frame-only set (c_001 yes, c_002 no — newest, so it is
        # the default selection on load)
        st5 = BatchState(
            "watch_seed", run_dir, {**settings, "endpoint": ep}, clips
        )
        for c in clips:
            k = clip_key(c)
            v = k != "clip_002"
            st5.results[k] = {
                "clip": str(c),
                "is_curling_throw": v,
                "confidence": 0.9,
                "error": None,
            }
        st5.status = "done"
        st5.save()
        st7 = BatchState(
            "cutset_batch", run_dir, {**settings, "endpoint": ep}, clips
        )
        for name, v in (("c_001", True), ("c_002", False)):
            st7.results[name] = {
                "clip": str(set_dir / name),
                "is_curling_throw": v,
                "confidence": 0.8,
                "error": None,
            }
        st7.status = "done"
        st7.save()
        # save() stamps second-precision updated_at, and this run dir holds
        # several batches from earlier sections, so force a deterministic
        # recency order (cutset_batch newest -> default on load).
        for pid, ts in [
            ("watch_seed", "2098-01-01T00:00:00+00:00"),
            ("cutset_batch", "2099-01-01T00:00:00+00:00"),
        ]:
            p = run_dir / "gui_batches" / f"{pid}.json"
            doc = json.loads(p.read_text())
            doc["updated_at"] = ts
            p.write_text(json.dumps(doc))

        watch.set_run_dir_text(str(run_dir))
        # frame-set batch is active: ONLY the c_NNN clips are shown — the
        # root-level original clips stay hidden (user-specified)
        check(
            "frame-set batch shows only c_NNN clips (originals hidden)",
            cond=(
                len(watch._entries) == 2
                and [e["key"] for e in watch._entries] == ["c_001", "c_002"]
                and [t["key"] for t in watch._throws] == ["c_001"]
            ),
            detail=f"entries={[e['key'] for e in watch._entries]}",
        )
        check(
            "c_NNN timestamps from the manifest (12 s / 15 s)",
            cond=(
                watch._entries[0]["start_ms"] == 12000
                and watch._entries[1]["start_ms"] == 15000
            ),
            detail=f"starts={[e['start_ms'] for e in watch._entries]}",
        )
        check(
            "timeline got the c_NNN marker",
            cond=len(watch.timeline._markers) == 1,
        )
        check(
            "watch tab: precision undefined until labels exist",
            cond=(
                "precision — (no labels yet)" in watch.stats_label.text()
                and "no labels yet" in watch.stats_label.text()
            ),
            detail=watch.stats_label.text(),
        )

        # switch to the original-clips batch: the root-level clips come back
        idx = watch.batch_combo.findData("watch_seed")
        watch.batch_combo.setCurrentIndex(idx)
        app.processEvents()
        check(
            "original-clips batch shows the root-level clips",
            cond=(
                len(watch._entries) == 3
                and [t["key"] for t in watch._throws]
                == ["clip_000", "clip_001"]
            ),
            detail=f"throws={[t['key'] for t in watch._throws]}",
        )
        check(
            "throw timestamps = index * clip length",
            cond=(
                watch._entries[0]["start_ms"] == 0
                and watch._entries[1]["start_ms"] == 5000
                and watch._entries[2]["start_ms"] == 10000
            ),
            detail=f"starts={[e['start_ms'] for e in watch._entries]}",
        )
        check("timeline got markers", cond=len(watch.timeline._markers) == 2)

        # label one of the model-yes throws: precision counts a model-yes as
        # true only when it carries a throw label (unlabeled clip_000 is the
        # false positive -> 1/2), recall 1/1
        save_labels(run_dir, {"clip_001": True})
        watch.refresh_stats()
        check(
            "precision = labeled model-yes / all model-yes",
            cond=(
                "precision 1/2" in watch.stats_label.text()
                and "recall 1/1" in watch.stats_label.text()
            ),
            detail=watch.stats_label.text(),
        )

        # override clip_000 (model yes -> no): excluded from throws +
        # timeline; label-based precision is unaffected by overrides
        watch._cycle_override("clip_000")
        # overrides are per-batch: the active batch is watch_seed (the
        # newest batch's file would be empty)
        check(
            "override persisted",
            cond=load_overrides(run_dir, "watch_seed")
            .get("clip_000", {})
            .get("verdict")
            is False,
        )
        check(
            "override removed throw",
            cond=[t["key"] for t in watch._throws] == ["clip_001"],
        )
        check(
            "precision unchanged by the override (labels decide)",
            cond="precision 1/2" in watch.stats_label.text(),
            detail=watch.stats_label.text(),
        )
        kinds = {k for _, k, _ in watch.timeline._markers}
        check(
            "timeline shows excluded marker",
            cond="excluded" in kinds,
            detail=f"kinds={kinds}",
        )

        # override clip_002 (model no -> yes): added to the throws
        watch._cycle_override("clip_002")
        check(
            "override-in adds throw",
            cond=sorted(t["key"] for t in watch._throws)
            == ["clip_001", "clip_002"],
        )

        # cycle back: clip_000 override cleared (model yes returns)
        watch._cycle_override("clip_000")  # now -> override YES (redundant)
        watch._cycle_override("clip_000")  # now -> cleared
        check(
            "override cycled back to model",
            cond="clip_000" not in load_overrides(run_dir, "watch_seed"),
        )

        # ---- Watch tab: play state across throw jumps + shortcuts --- #
        print("[11b] Watch tab: autoplay preserved + shortcuts ...")
        win.show()
        # make the Watch tab visible (focus needs it)
        central = win.centralWidget()
        if isinstance(central, QTabWidget):
            central.setCurrentIndex(2)
        app.processEvents()
        # neutral focus target (not a text field)
        target = watch.player._btn
        target.setFocus()
        app.processEvents()

        def _wait_pos(expected: int, tol: int = 600) -> bool:
            deadline = time.time() + 15
            while time.time() < deadline:
                app.processEvents()
                if abs(watch.player.position_ms() - expected) <= tol:
                    return True
                time.sleep(0.05)
            return False

        def _wait_playing_near(lo: int, hi: int) -> bool:
            # wide window on purpose: while playing, position drifts forward
            # from the seek target, so an exact match would be a timing race
            deadline = time.time() + 15
            while time.time() < deadline:
                app.processEvents()
                pos = watch.player.position_ms()
                if watch.player.is_playing() and lo <= pos <= hi:
                    return True
                time.sleep(0.05)
            return False

        # a playing video keeps playing across throw jumps (was toggled off
        # before)
        watch.player.seek_ms(0)
        _wait_pos(0)
        watch.player.set_playing(playing=True)
        deadline = time.time() + 15
        while time.time() < deadline and not watch.player.is_playing():
            app.processEvents()
            time.sleep(0.05)
        check(
            "player playing before throw jump", cond=watch.player.is_playing()
        )
        # ~0s -> clip_001 @ 5s (throws at 0/5/10s)
        watch._next_throw()
        check(
            "next throw keeps a playing video playing",
            cond=_wait_playing_near(4000, 7000),
            detail=f"pos={watch.player.position_ms()}",
        )
        # ~5s -> clip_000 @ 0s
        watch._prev_throw()
        check(
            "previous throw keeps a playing video playing",
            cond=_wait_playing_near(0, 2000),
            detail=f"pos={watch.player.position_ms()}",
        )

        # a paused video stays paused across throw jumps
        watch.player.set_playing(playing=False)
        app.processEvents()
        watch._next_throw()  # ~0s -> clip_001 @ 5s
        check(
            "throw jump keeps a paused video paused",
            cond=_wait_pos(5000) and not watch.player.is_playing(),
            detail=f"pos={watch.player.position_ms()}",
        )

        # arrow keys seek +/- one clip; N/P jump to next/previous throw
        watch.player.seek_ms(6000)
        check(
            "seek to 6s settled",
            cond=_wait_pos(6000),
            detail=f"pos={watch.player.position_ms()}",
        )
        QTest.keyClick(target, Qt.Key.Key_Left)
        check(
            "Left arrow rewinds one clip",
            cond=_wait_pos(1000),
            detail=f"pos={watch.player.position_ms()}",
        )
        QTest.keyClick(target, Qt.Key.Key_Right)
        check(
            "Right arrow forwards one clip",
            cond=_wait_pos(6000),
            detail=f"pos={watch.player.position_ms()}",
        )
        # from ~6s: next throw after 7s = clip_002 @ 10s
        QTest.keyClick(target, Qt.Key.Key_N)
        check(
            "N jumps to the next throw",
            cond=_wait_pos(10000),
            detail=f"pos={watch.player.position_ms()}",
        )
        # from ~10s: previous throw before 8.5s = clip_001 @ 5s
        QTest.keyClick(target, Qt.Key.Key_P)
        check(
            "P jumps to the previous throw",
            cond=_wait_pos(5000),
            detail=f"pos={watch.player.position_ms()}",
        )

        # shortcuts must not fire while a text field has focus
        watch.run_edit.setFocus()
        app.processEvents()
        pos_before = watch.player.position_ms()
        QTest.keyClick(watch.run_edit, Qt.Key.Key_Right)
        time.sleep(0.3)
        app.processEvents()
        check(
            "arrows ignored while editing the run-dir field",
            cond=abs(watch.player.position_ms() - pos_before) <= 600,
            detail=(f"pos={watch.player.position_ms()} before={pos_before}"),
        )

        # ---- Watch tab: per-batch selector + override isolation ------- #
        print("[11c] Watch tab batch selector ...")
        out2 = tmp / "watch2"
        pw2 = PreprocessWorker(src, 5.0, 4.0, 4, out2)
        pw2_failures: list[str] = []
        pw2.failed.connect(pw2_failures.append)
        pw2.run()
        check(
            "second run dir created",
            cond=not pw2_failures,
            detail=f"{pw2_failures}",
        )
        run2 = next(d for d in out2.iterdir() if d.is_dir())
        clips2 = sorted(run2.glob("clip_*/clip_*.mp4"))
        check(
            "second run dir has 3 clips",
            cond=len(clips2) == 3,
            detail=f"n={len(clips2)}",
        )

        # two batches with distinct verdicts (alt_two saved last -> newest)
        b1 = BatchState("alt_one", run2, {**settings, "endpoint": ep}, clips2)
        b2 = BatchState("alt_two", run2, {**settings, "endpoint": ep}, clips2)
        for c in clips2:
            k = clip_key(c)
            b1.results[k] = {
                "clip": str(c),
                "is_curling_throw": k == "clip_000",
                "confidence": 0.9,
                "error": None,
            }
            b2.results[k] = {
                "clip": str(c),
                "is_curling_throw": k == "clip_002",
                "confidence": 0.8,
                "error": None,
            }
        b1.status = "done"
        b1.save()
        b2.status = "done"
        b2.save()
        # save() stamps second-precision updated_at, so back-to-back saves can
        # tie; force a deterministic recency order (alt_two newest)
        for pid, ts in [
            ("alt_one", "2026-01-01T00:00:00+00:00"),
            ("alt_two", "2026-01-02T00:00:00+00:00"),
        ]:
            p = run2 / "gui_batches" / f"{pid}.json"
            doc = json.loads(p.read_text())
            doc["updated_at"] = ts
            p.write_text(json.dumps(doc))

        watch.set_run_dir_text(str(run2))
        check(
            "batch selector visible with >1 batch",
            cond=watch.batch_combo.isVisible(),
        )
        check(
            "selector lists both batches, newest is the default",
            cond=(
                watch.batch_combo.count() == 2 and watch._batch_id == "alt_two"
            ),
            detail=f"count={watch.batch_combo.count()} id={watch._batch_id}",
        )
        check(
            "default (newest) batch's throws shown",
            cond=[t["key"] for t in watch._throws] == ["clip_002"],
            detail=f"throws={[t['key'] for t in watch._throws]}",
        )

        # switch to the other batch: the throws swap in place (no reload)
        watch.batch_combo.setCurrentIndex(
            watch.batch_combo.findData("alt_one")
        )
        app.processEvents()
        check(
            "switching batch swaps the throws",
            cond=[t["key"] for t in watch._throws] == ["clip_000"],
            detail=f"throws={[t['key'] for t in watch._throws]}",
        )

        # overrides are per-batch: overriding in alt_one leaves alt_two clean
        watch._cycle_override("clip_000")  # alt_one model-yes -> no
        check(
            "override stored on the active batch only",
            cond=(
                load_overrides(run2, "alt_one")
                .get("clip_000", {})
                .get("verdict")
                is False
                and load_overrides(run2, "alt_two") == {}
            ),
        )

        # ---- VideoPlayerWidget playback regression (offscreen) ----- #
        # Guards the mediaStatusChanged handler: if it raises (e.g. a bad
        # enum name), EndOfMedia never resets the button and this check
        # fails.
        print("[12] VideoPlayerWidget plays through EndOfMedia ...")
        short = tmp / "short.mp4"
        subprocess.run(
            [
                FFMPEG,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=320x180:rate=30",
                "-t",
                "2",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(short),
            ],
            check=True,
        )
        vp = VideoPlayerWidget(speeds=(1.0,))
        vp.load(short)
        deadline = time.time() + 15
        while time.time() < deadline and vp.duration_ms() <= 0:
            app.processEvents()
            time.sleep(0.05)
        check(
            "player detected duration",
            cond=vp.duration_ms() > 0,
            detail=f"dur={vp.duration_ms()}",
        )
        vp.toggle_playback()
        t0 = time.time()
        while time.time() - t0 < 20:
            app.processEvents()
            time.sleep(0.05)
            if (
                vp._btn.text() == "Play"
                and vp.position_ms() >= vp.duration_ms() - 250
            ):
                break
        check(
            "playback reached EndOfMedia (status handler did not crash)",
            cond=(
                vp._btn.text() == "Play"
                and vp.position_ms() >= vp.duration_ms() - 250
            ),
            detail=(
                f"btn={vp._btn.text()!r} pos={vp.position_ms()} "
                f"dur={vp.duration_ms()}"
            ),
        )

        # ---- batch row drives the clip source; delete a batch ---------- #
        print("[13] Batch selection syncs clip source; delete batch ...")
        sdir = run_dir / "cut_clips_final"
        # real clip dirs (with a frame) so clip_key() keys records by dir
        for name in ("c_001", "c_002"):
            (sdir / name).mkdir()
            (sdir / name / "frame_0001.jpg").write_bytes(b"")
        st8 = BatchState(
            "src_sync",
            run_dir,
            {**settings, "endpoint": ep},
            [sdir / "c_001", sdir / "c_002"],
        )
        st8.save()
        save_overrides(
            run_dir,
            {"c_001": {"verdict": True, "updated_at": "t"}},
            batch_id="src_sync",
        )
        analyze._refresh_batches()
        analyze.source_combo.setCurrentIndex(0)
        app.processEvents()

        def _rows() -> dict[str, int]:
            out: dict[str, int] = {}
            for r in range(analyze.batch_table.rowCount()):
                it0 = analyze.batch_table.item(r, 0)
                if it0 is not None:
                    out[it0.text()] = r
            return out

        analyze.batch_table.selectRow(_rows()["src_sync"])
        app.processEvents()
        check(
            "selecting a batch switches the clip source combo",
            cond=analyze.source_combo.currentData() == "cut_clips_final",
            detail=f"source={analyze.source_combo.currentData()}",
        )

        # ---- the model column follows the selected batch --------------- #
        st_a = BatchState(
            "view_a",
            run_dir,
            {**settings, "endpoint": ep},
            [sdir / "c_001", sdir / "c_002"],
        )
        st_a.results = {
            "c_001": {"clip": str(sdir / "c_001"), "is_curling_throw": True},
            "c_002": {"clip": str(sdir / "c_002"), "is_curling_throw": False},
        }
        st_a.save()
        st_b = BatchState(
            "view_b",
            run_dir,
            {**settings, "endpoint": ep},
            [sdir / "c_001", sdir / "c_002"],
        )
        st_b.results = {
            "c_001": {"clip": str(sdir / "c_001"), "is_curling_throw": False},
            "c_002": {"clip": str(sdir / "c_002"), "is_curling_throw": True},
        }
        st_b.save()
        analyze._refresh_batches()
        pane = analyze.browse_pane

        def _settle() -> None:
            """Drain loader restarts until no load is in flight."""
            for _ in range(10):
                pane.wait_loader()
                app.processEvents()
                if (
                    pane._loader is None or not pane._loader.isRunning()
                ) and not pane._pending_force:
                    return

        def _model_cells() -> tuple[str, str]:
            return pane._model_text("c_001"), pane._model_text("c_002")

        analyze.batch_table.selectRow(_rows()["view_a"])
        _settle()
        check(
            "the batch pick survives the clip-source reload",
            cond=pane._batch_id == "view_a",
            detail=f"pick={pane._batch_id}",
        )
        check(
            "selecting batch A shows batch A's model answers",
            cond=(
                _model_cells()[0].startswith("YES")
                and _model_cells()[1].startswith("no")
            ),
            detail=" / ".join(_model_cells()),
        )
        check(
            "the stats label names the batch the verdicts come from",
            cond="batch view_a" in pane.stats_label.text(),
            detail=pane.stats_label.text(),
        )
        analyze.batch_table.selectRow(_rows()["view_b"])
        _settle()
        check(
            "selecting batch B shows batch B's model answers",
            cond=(
                _model_cells()[0].startswith("no")
                and _model_cells()[1].startswith("YES")
            ),
            detail=" / ".join(_model_cells()),
        )

        def _button_row(btn: QPushButton) -> object:
            """The nested layout holding btn, or None if not nested."""
            parent = btn.parentWidget()
            lay = parent.layout() if parent is not None else None
            if lay is None:
                return None
            for i in range(lay.count()):
                item = lay.itemAt(i)
                if item is None:
                    continue
                sub = item.layout()
                if sub is not None:
                    for j in range(sub.count()):
                        sub_item = sub.itemAt(j)
                        if sub_item is not None and sub_item.widget() is btn:
                            return sub
                elif item.widget() is btn:
                    return None
            return None

        row = _button_row(analyze.del_batch_btn)
        check(
            "delete is the 5th button in the batch action row",
            cond=row is not None
            and all(
                _button_row(b) is row
                for b in (
                    analyze.dry_btn,
                    analyze.start_btn,
                    analyze.pause_btn,
                    analyze.resume_btn,
                )
            ),
        )
        analyze.batch_table.selectRow(_rows()["src_sync"])
        app.processEvents()

        real_box = analyze_mod.QMessageBox

        class _AutoYes:
            StandardButton = real_box.StandardButton

            @staticmethod
            def question(*_args: object, **_kwargs: object) -> object:
                """Always answer Yes so delete runs offscreen."""
                return real_box.StandardButton.Yes

        with mock.patch.object(analyze_mod, "QMessageBox", _AutoYes):
            analyze._delete_selected_batch()
        app.processEvents()
        check(
            "delete removes the batch state and its overrides",
            cond=(
                not (run_dir / "gui_batches" / "src_sync.json").exists()
                and not (
                    run_dir / "gui_batches" / "src_sync.overrides.json"
                ).exists()
            ),
        )
        analyze._refresh_batches()
        check(
            "deleted batch is gone from the table",
            cond="src_sync" not in _rows(),
        )

        win.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"\nALL {len(PASS)} CHECKS PASSED")


if __name__ == "__main__":
    main()
