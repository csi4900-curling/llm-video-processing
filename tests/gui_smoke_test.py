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


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QTabWidget  # noqa: E402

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
                PROJECT_ROOT / "prompts" / "wheelchair_curling.md"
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

        # ---- metrics (recall vs labels, precision vs overrides) ----- #
        print("[4b] compute_metrics ...")
        verdicts = {"a": True, "b": True, "c": False, "d": None}
        # labeled throws: a (model yes), c (model no); b: confirmed false
        # positive
        labels = {"a": True, "c": True}
        ovr = {"b": {"verdict": False}}
        m = compute_metrics(verdicts, labels, ovr)
        check(
            "recall = labeled throws model also said yes / all labeled",
            cond=m["recall_num"] == 1 and m["recall_den"] == 2,
            detail=f"m={m}",
        )
        check(
            "precision = model-yes minus overridden-to-no / model-yes",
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
            cond="—" in format_metrics(compute_metrics({}, {}, {})),
        )
        # partial-batch semantics: labeled throws without a record are
        # pending, not misses
        m2 = compute_metrics({"a": True}, {"a": True, "z": True}, {})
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
        empty_pending = compute_metrics({}, {"z": True}, {})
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
        # all 3 clips are model-yes here; clip_002's leftover override is
        # verdict=True (not a false positive), so precision stays 3/3 and
        # recall is 1/1
        check(
            "browse pane shows recall/precision",
            cond=(
                "recall 1/1" in pane.stats_label.text()
                and "precision 3/3" in pane.stats_label.text()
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
        # seed a batch state so the run dir has model results (2 yes, 1 no)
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
        # force watch_seed to be the newest batch: save() stamps second
        # precision, and this run dir holds several batches from earlier
        # sections, so without this the "newest" pick could be flaky.
        p = run_dir / "gui_batches" / "watch_seed.json"
        doc = json.loads(p.read_text())
        doc["updated_at"] = "2099-01-01T00:00:00+00:00"
        p.write_text(json.dumps(doc))

        watch.set_run_dir_text(str(run_dir))
        check(
            "watch tab found clips + throws",
            cond=(
                len(watch._entries) == 3
                and [t["key"] for t in watch._throws]
                == ["clip_000", "clip_001"]
            ),
            detail=f"throws={[t['key'] for t in watch._throws]}",
        )
        check(
            "watch tab shows precision, recall undefined (no labels)",
            cond=(
                "precision 2/2" in watch.stats_label.text()
                and "no labels yet" in watch.stats_label.text()
            ),
            detail=watch.stats_label.text(),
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

        # override clip_000 (model yes -> no): excluded from throws +
        # timeline, and counts as a confirmed false positive -> precision
        # drops to 1/2
        watch._cycle_override("clip_000")
        check(
            "override persisted",
            cond=load_overrides(run_dir).get("clip_000", {}).get("verdict")
            is False,
        )
        check(
            "override removed throw",
            cond=[t["key"] for t in watch._throws] == ["clip_001"],
        )
        check(
            "precision reflects the false positive",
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
            cond="clip_000" not in load_overrides(run_dir),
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
        watch.batch_combo.setCurrentIndex(watch.batch_combo.findData("alt_one"))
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
                load_overrides(run2, "alt_one").get("clip_000", {}).get(
                    "verdict"
                )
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

        win.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"\nALL {len(PASS)} CHECKS PASSED")


if __name__ == "__main__":
    main()
