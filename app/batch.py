"""Batch state and background workers for the GUI.

A *batch* is a set of clips from one run dir plus a snapshot of the
classification settings. Its progress is persisted to
``<run_dir>/gui_batches/<batch_id>.json`` after every clip, so a batch can be
paused — or the app closed mid-run — and resumed later: completed (non-error)
clips are skipped on resume, errored clips are retried.

Also owns the small per-run-dir metadata files the tabs share:

- ``run_info.json``   — source video + clip length, written by preprocessing
- ``labels.json``     — the user's own throw labels (throws only; absence = no)
- ``overrides.json``  — per-clip overrides of the *model's* verdict
- ``gui_batches/``    — one state file per classification batch

All heavy lifting reuses the CLI code: ``preprocess_video.split_video``,
``vp_common.extract_frames``, ``classify_curling.classify_one``. Nothing here
loads a local ML model or duplicates request-building logic.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import requests
from PySide6.QtCore import QThread, Signal

import classify_curling as cc
import preprocess_video as pv
import vp_common as vpc


BATCHES_DIRNAME = "gui_batches"
LABELS_FILENAME = "labels.json"
OVERRIDES_FILENAME = "overrides.json"
RUN_INFO_FILENAME = "run_info.json"

CLIP_INDEX_RE = re.compile(r"(\d+)$")


def now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string (second precision)."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def _atomic_write(path: Path, text: str) -> None:
    """Write text to path atomically (temp file + rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def clip_key(clip: Path) -> str:
    """Stable key for a clip within its run dir: the clip folder name."""
    return Path(clip).parent.name


def clip_index(clip: Path) -> int | None:
    """Numeric index parsed from the clip folder name, else None."""
    m = CLIP_INDEX_RE.search(Path(clip).parent.name)
    return int(m.group(1)) if m else None


# --------------------------------------------------------------------------- #
# Per-run-dir metadata files
# --------------------------------------------------------------------------- #


def write_run_info(
    run_dir: Path, source_video: Path, clip_length: float, n_clips: int
) -> None:
    """Write run_info.json (source video + clip length) for a new run dir."""
    _atomic_write(
        Path(run_dir) / RUN_INFO_FILENAME,
        json.dumps(
            {
                "source_video": str(source_video),
                "clip_length": clip_length,
                "n_clips": n_clips,
                "created_at": now_iso(),
            },
            indent=2,
        ),
    )


def read_run_info(run_dir: Path) -> dict | None:
    """Read run_info.json; None if missing, unreadable, or not a dict."""
    try:
        doc = json.loads(
            (Path(run_dir) / RUN_INFO_FILENAME).read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError):
        return None
    return doc if isinstance(doc, dict) else None


def load_labels(run_dir: Path) -> dict[str, bool]:
    """The user's own labels: {clip_key: True} for throws only."""
    try:
        data = json.loads(
            (Path(run_dir) / LABELS_FILENAME).read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError):
        return {}
    return {k: bool(v) for k, v in data.items() if isinstance(k, str)}


def save_labels(run_dir: Path, labels: dict[str, bool]) -> None:
    """Persist the user's labels (throws only) to labels.json."""
    throws = {k: True for k, v in sorted(labels.items()) if v}
    _atomic_write(
        Path(run_dir) / LABELS_FILENAME, json.dumps(throws, indent=2)
    )


def _read_json(path: Path) -> object:
    """Parse a JSON file; None if missing or unreadable."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _clean_overrides(data: object) -> dict[str, dict]:
    """Keep only well-formed {clip_key: {"verdict": bool, ...}} entries."""
    if not isinstance(data, dict):
        return {}
    return {
        k: v
        for k, v in data.items()
        if isinstance(v, dict) and isinstance(v.get("verdict"), bool)
    }


def overrides_path(run_dir: Path, batch_id: str) -> Path:
    """Per-batch overrides file: gui_batches/<id>.overrides.json."""
    return Path(run_dir) / BATCHES_DIRNAME / f"{batch_id}.overrides.json"


def load_overrides(
    run_dir: Path, batch_id: str | None = None
) -> dict[str, dict]:
    """Model-verdict overrides: {clip_key: {"verdict": bool, ...}}.

    Overrides are stored per batch (each batch corrects its own model output).
    With an explicit ``batch_id`` that batch's file is read. Without one, the
    run-level ``overrides.json`` wins when non-empty; otherwise the most
    recently updated batch's overrides are returned — a sensible default for
    callers that don't track a specific batch.
    """
    run_dir = Path(run_dir)
    if batch_id is not None:
        return _clean_overrides(_read_json(overrides_path(run_dir, batch_id)))
    data = _read_json(run_dir / OVERRIDES_FILENAME)
    cleaned = _clean_overrides(data)
    if cleaned:
        return cleaned
    batches = list_batches(run_dir)  # newest first
    if not batches:
        return {}
    return _clean_overrides(
        _read_json(overrides_path(run_dir, batches[0]["id"]))
    )


def save_overrides(
    run_dir: Path, overrides: dict[str, dict], batch_id: str | None = None
) -> None:
    """Persist model-verdict overrides (sorted by key).

    Written to the per-batch file when ``batch_id`` is given; otherwise to the
    run-level ``overrides.json`` (legacy location).
    """
    run_dir = Path(run_dir)
    path = (
        overrides_path(run_dir, batch_id)
        if batch_id is not None
        else run_dir / OVERRIDES_FILENAME
    )
    _atomic_write(path, json.dumps(dict(sorted(overrides.items())), indent=2))


def effective_verdict(
    rec: dict | None, overrides: dict[str, dict], key: str
) -> bool | None:
    """The clip's verdict after applying an override.

    The override wins, else the model's answer, else None (not classified /
    errored).
    """
    if key in overrides:
        return overrides[key]["verdict"]
    if rec is None or rec.get("is_curling_throw") is None:
        return None
    return bool(rec["is_curling_throw"])


def compute_metrics(
    model_verdicts: dict[str, bool | None],
    labels: dict[str, bool],
    overrides: dict[str, dict],
) -> dict:
    """Recall/precision for a run dir's clips (user-specified definitions).

    model_verdicts: clip_key -> RAW model verdict, only for clips that HAVE
                    a record in the current results source (absent = not
                    classified yet)
    labels:         the user's throw labels (clip_key -> True; absence =
                    no-throw)
    overrides:      model-verdict overrides (clip_key ->
                    {"verdict": bool, ...})

    recall    = labeled throws the model also called YES / labeled throws that
                have a verdict so far. Labeled throws not yet classified are
                reported as recall_pending, NOT counted as misses — a fresh or
                partial batch must not look like 0% recall.
    precision = model-YES clips not overridden to NO / all model-YES clips
                (an override of a model-yes clip to no is a confirmed false
                positive)
    """
    labeled = [k for k, v in labels.items() if v]
    classified = [k for k in labeled if k in model_verdicts]
    recall_num = sum(1 for k in classified if model_verdicts[k] is True)
    model_yes = [k for k, v in model_verdicts.items() if v is True]
    fp = sum(
        1 for k in model_yes if overrides.get(k, {}).get("verdict") is False
    )
    return {
        "recall_num": recall_num,
        "recall_den": len(classified),
        "recall_pending": len(labeled) - len(classified),
        "prec_num": len(model_yes) - fp,
        "prec_den": len(model_yes),
    }


def format_metrics(m: dict) -> str:
    """'precision 40/47 (85%)   recall 12/15 (80%)' style summary.

    Uses em-dashes when a metric is undefined and appends ', N pending'
    while labeled throws await classification.
    """
    if m["prec_den"]:
        prec = (
            f"precision {m['prec_num']}/{m['prec_den']} "
            f"({100 * m['prec_num'] / m['prec_den']:.0f}%)"
        )
    else:
        prec = "precision — (no model-yes yet)"
    if m["recall_den"]:
        rec = (
            f"recall {m['recall_num']}/{m['recall_den']} "
            f"({100 * m['recall_num'] / m['recall_den']:.0f}%)"
        )
        if m.get("recall_pending"):
            rec += f", {m['recall_pending']} pending"
    elif m.get("recall_pending"):
        rec = f"recall — ({m['recall_pending']} pending)"
    else:
        rec = "recall — (no labels yet)"
    return prec + "   " + rec


# --------------------------------------------------------------------------- #
# Batch state
# --------------------------------------------------------------------------- #


class BatchState:
    """One classification batch: settings snapshot + per-clip results."""

    def __init__(
        self, batch_id: str, run_dir: Path, settings: dict, clips: list[Path]
    ) -> None:
        """Create a new (unsaved) batch state."""
        self.id = batch_id
        self.run_dir = str(Path(run_dir).resolve())
        self.created_at = now_iso()
        self.updated_at = self.created_at
        self.status = "running"  # running | paused | done
        self.settings = dict(settings)
        self.clips = [str(c) for c in clips]
        # clip_key -> record (classify_one output)
        self.results: dict[str, dict] = {}

    @property
    def path(self) -> Path:
        """The batch state file for this batch."""
        return Path(self.run_dir) / BATCHES_DIRNAME / f"{self.id}.json"

    def to_dict(self) -> dict:
        """Serialize the batch state for JSON storage."""
        return {
            "id": self.id,
            "run_dir": self.run_dir,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "status": self.status,
            "settings": self.settings,
            "clips": self.clips,
            "results": self.results,
        }

    def save(self) -> None:
        """Persist the batch state to its file (updating updated_at)."""
        self.updated_at = now_iso()
        _atomic_write(self.path, json.dumps(self.to_dict(), indent=2))

    @classmethod
    def from_file(cls, path: Path) -> BatchState:
        """Load a batch state from its JSON file."""
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        state = cls(
            doc["id"],
            doc["run_dir"],
            doc.get("settings", {}),
            [Path(c) for c in doc.get("clips", [])],
        )
        state.created_at = doc.get("created_at", state.created_at)
        state.updated_at = doc.get("updated_at", state.updated_at)
        state.status = doc.get("status", "paused")
        state.results = {
            k: r
            for k, r in doc.get("results", {}).items()
            if isinstance(r, dict)
        }
        return state

    def record_for(self, clip: Path) -> dict | None:
        """The stored record for a clip, or None if not classified yet."""
        return self.results.get(clip_key(clip))

    def is_done(self, clip: Path) -> bool:
        """True if the clip has a completed (non-error) record."""
        rec = self.record_for(clip)
        return rec is not None and not rec.get("error")

    def pending(self) -> list[Path]:
        """Clips still to classify (missing record, or errored -> retried)."""
        return [Path(c) for c in self.clips if not self.is_done(Path(c))]

    @property
    def n_done(self) -> int:
        """Number of clips with a completed (non-error) record."""
        return sum(1 for c in self.clips if self.is_done(Path(c)))


def list_batches(run_dir: Path) -> list[dict]:
    """Summaries of all batches stored under a run dir, newest first."""
    d = Path(run_dir) / BATCHES_DIRNAME
    out: list[dict] = []
    if d.is_dir():
        for p in sorted(d.glob("*.json")):
            if p.name.endswith(".overrides.json"):
                continue  # per-batch override files, not batch state
            try:
                doc = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            results = [
                r
                for r in doc.get("results", {}).values()
                if isinstance(r, dict)
            ]
            out.append(
                {
                    "id": doc.get("id", p.stem),
                    "status": doc.get("status", "?"),
                    "done": sum(1 for r in results if not r.get("error")),
                    "total": len(doc.get("clips", [])),
                    "model": (doc.get("settings") or {}).get("model"),
                    "updated_at": doc.get("updated_at", ""),
                }
            )
    return sorted(out, key=lambda b: b["updated_at"] or "", reverse=True)


def load_batch(run_dir: Path, batch_id: str) -> BatchState:
    """Load one stored batch by id; raise FileNotFoundError if absent."""
    path = Path(run_dir) / BATCHES_DIRNAME / f"{batch_id}.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    return BatchState.from_file(path)


# --------------------------------------------------------------------------- #
# Results lookup for the browse pane
# --------------------------------------------------------------------------- #


def newest_results_file(run_dir: Path) -> tuple[Path, str] | None:
    """Stat-only scan (no parsing) for the newest results source.

    Finds the most recently modified results source for a run dir — batch
    state files (gui_batches/*.json) or final results_*.json. Returns
    (path, display_name) or None.
    """
    run_dir = Path(run_dir)
    candidates: list[tuple[float, str, Path]] = []
    bd = run_dir / BATCHES_DIRNAME
    if bd.is_dir():
        for p in bd.glob("*.json"):
            if p.name.endswith(".overrides.json"):
                continue  # per-batch override files, not results sources
            try:
                candidates.append((p.stat().st_mtime, f"batch {p.stem}", p))
            except OSError:
                continue
    for p in run_dir.glob("results_*.json"):
        try:
            candidates.append((p.stat().st_mtime, p.name, p))
        except OSError:
            continue
    if not candidates:
        return None
    candidates.sort(key=lambda t: t[0], reverse=True)
    return candidates[0][2], candidates[0][1]


def parse_results_file(path: Path) -> dict[str, dict]:
    """Parse one results source (batch state or CLI results JSON).

    Returns {clip_key: record}.
    """
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    raw = doc.get("results")
    records = list(raw.values()) if isinstance(raw, dict) else (raw or [])
    return {
        clip_key(Path(r["clip"])): r
        for r in records
        if isinstance(r, dict) and r.get("clip")
    }


def latest_results_map(run_dir: Path) -> tuple[str | None, dict[str, dict]]:
    """Newest per-clip results for a run dir (synchronous).

    Parses only the newest source. Returns (source_name, {clip_key: record}).
    """
    cand = newest_results_file(run_dir)
    if cand is None:
        return None, {}
    path, name = cand
    try:
        return name, parse_results_file(path)
    except (OSError, json.JSONDecodeError):
        return name, {}


class ResultsLoader(QThread):
    """Parse the newest results file off the GUI thread.

    The state/results files grow to tens of MB over a full match (thinking
    text included), so parsing them on the GUI thread would hitch the UI.
    Emits loaded(source_name_or_None, {clip_key: record}).
    """

    loaded = Signal(object, object)

    def __init__(self, run_dir: Path) -> None:
        """Create a loader for one run dir."""
        super().__init__()
        self.run_dir = Path(run_dir)

    def run(self) -> None:
        """Parse the newest results file and emit loaded()."""
        cand = newest_results_file(self.run_dir)
        if cand is None:
            self.loaded.emit(None, {})
            return
        path, name = cand
        try:
            rmap = parse_results_file(path)
        except (OSError, json.JSONDecodeError):
            rmap = {}
        self.loaded.emit(name, rmap)


# --------------------------------------------------------------------------- #
# QThread workers
# --------------------------------------------------------------------------- #


class PreprocessWorker(QThread):
    """Split a video into clips, then extract frames from every clip."""

    log = Signal(str)
    progress = Signal(int, int)  # current clip index (1-based), total
    finished_ok = Signal(str, int, list)  # run_dir, n_clips, [error strings]
    failed = Signal(str)

    def __init__(
        self,
        video: Path,
        clip_length: float,
        fps: float,
        jpeg_q: int,
        output_root: Path,
    ) -> None:
        """Create a preprocessing worker for one source video."""
        super().__init__()
        self.video = Path(video)
        self.clip_length = clip_length
        self.fps = fps
        self.jpeg_q = jpeg_q
        self.output_root = Path(output_root)

    def run(self) -> None:
        """Run the full preprocess pipeline; emit finished_ok or failed."""
        try:
            self.log.emit(
                f"splitting {self.video.name} into "
                f"{self.clip_length:g}s clips ..."
            )

            # A PySide6 signal instance is not directly callable as a
            # callback, so wrap it in a function.
            def progress_cb(i: int, n: int) -> None:
                self.progress.emit(i, n)

            run_dir, clips = pv.split_video(
                self.video,
                self.clip_length,
                self.output_root,
                progress=progress_cb,
            )
            write_run_info(run_dir, self.video, self.clip_length, len(clips))
            self.log.emit(f"run dir: {run_dir}")
            errors: list[str] = []
            for c in clips:
                try:
                    frames = vpc.extract_frames(c, self.fps, self.jpeg_q)
                    self.log.emit(
                        f"{c.parent.name}: {len(frames)} frames "
                        f"@ {self.fps:g} fps"
                    )
                except (OSError, RuntimeError) as e:
                    # keep going; report at the end (CLI semantics)
                    errors.append(f"{c.parent.name}: {e}")
                    self.log.emit(f"{c.parent.name}: FAILED — {e}")
            self.finished_ok.emit(str(run_dir), len(clips), errors)
        except Exception as e:  # noqa: BLE001
            # QThread boundary: any failure must surface via failed(), not
            # escape into Qt's thread machinery.
            self.failed.emit(str(e))


class BatchWorker(QThread):
    """Classify a batch's clips with pause/resume, persisting after each clip.

    Pause semantics: no new requests are started; in-flight ones finish and
    are saved. Stop (used on app exit) is the same, then the loop exits —
    the batch stays resumable from its state file.
    """

    log = Signal(str)
    progress = Signal(int, int, str, object)  # done, total, clip name, record
    status_changed = Signal(str)  # "running" | "paused" | "done"
    batch_finished = Signal(dict)  # summary

    def __init__(self, state: BatchState) -> None:
        """Create a worker that classifies the clips of one batch."""
        super().__init__()
        self.state = state
        self._stop_evt = threading.Event()
        self._pause_evt = threading.Event()  # set == paused

    # -- control (called from the UI thread) -------------------------------- #

    def pause(self) -> None:
        """Pause after in-flight requests finish; the batch stays saved."""
        self._pause_evt.set()
        self.status_changed.emit("paused")

    def resume(self) -> None:
        """Resume a paused batch."""
        self._pause_evt.clear()
        self.status_changed.emit("running")

    def stop(self) -> None:
        """Drain in-flight requests, then exit; the batch remains resumable."""
        self._stop_evt.set()
        self._pause_evt.clear()

    # -- helpers -------------------------------------------------------- #

    @staticmethod
    def headers_for(s: dict) -> dict:
        """Build the request headers (same key resolution as the CLI)."""
        # Key resolution (flag > env var > .env; real env vars win over .env).
        key = (
            s.get("api_key")
            or os.environ.get("OPENAI_API_KEY")
            or vpc.load_env_file(cc.ENV_FILE).get("OPENAI_API_KEY")
        )
        if key == "your-api-key-here":  # untouched placeholder in .env
            key = None
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        return headers

    @staticmethod
    def namespace_for(s: dict) -> argparse.Namespace:
        """Build the argparse.Namespace classify_one/build_payload expect."""
        return argparse.Namespace(
            model=s["model"],
            mode=s["mode"],
            fps=s["fps"],
            jpeg_q=s["jpeg_q"],
            temperature=s.get("temperature"),
            max_tokens=s.get("max_tokens", 0),
            thinking=s["thinking"],
            extra_body=s.get("extra_body"),
            retries=s["retries"],
            timeout=s["timeout"],
        )

    def _write_final_results(self) -> Path:
        """Write the CLI-compatible results JSON once a batch is complete."""
        s = self.state.settings
        run_dir = Path(self.state.run_dir)
        ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        out_name = (
            f"results_{s['model'].replace('/', '_')}_{s['thinking']}_{ts}.json"
        )
        out_path = run_dir / out_name
        results = [
            self.state.results[clip_key(Path(c))] for c in self.state.clips
        ]
        n_yes = sum(1 for r in results if r["is_curling_throw"] is True)
        n_no = sum(1 for r in results if r["is_curling_throw"] is False)
        n_err = sum(1 for r in results if r.get("error"))
        ct_kwargs, top = vpc.resolve_thinking(s["thinking"])
        doc = {
            "run": {
                "timestamp_utc": now_iso(),
                "endpoint": s["endpoint"],
                "model": s["model"],
                "model_source": s.get("model_source", "flag"),
                "mode": s["mode"],
                "fps": s["fps"],
                "temperature": s.get("temperature"),
                "max_tokens": cc.resolved_max_tokens(self.namespace_for(s)),
                "thinking": {
                    "level": s["thinking"],
                    **(
                        {"chat_template_kwargs": ct_kwargs}
                        if ct_kwargs
                        else {}
                    ),
                    **top,
                },
                "concurrency": s["concurrency"],
                "system_prompt_file": str(s["system_prompt"]),
                "n_clips": len(results),
                "n_yes": n_yes,
                "n_no": n_no,
                "n_errors": n_err,
            },
            "results": results,
        }
        _atomic_write(out_path, json.dumps(doc, indent=2))
        return out_path

    # -- main loop ------------------------------------------------------- #

    def run(self) -> None:
        """Classify pending clips (pause/resume); persist after each clip."""
        state = self.state
        s = state.settings
        try:
            if not s.get("model"):
                loaded = cc.detect_loaded_model(
                    s["endpoint"], self.headers_for(s)
                )
                if loaded:
                    s["model"] = loaded[0]
                    s["model_source"] = (
                        f"loaded from server ({len(loaded)} loaded)"
                    )
                else:
                    s["model"] = cc.DEFAULT_MODEL
                    s["model_source"] = (
                        "default (no loaded model detected; fallback)"
                    )
                self.log.emit(f"model: {s['model']} [{s['model_source']}]")
                state.save()

            ns = self.namespace_for(s)
            system_prompt = vpc.load_system_prompt(s["system_prompt"])
            url = s["endpoint"].rstrip("/") + "/chat/completions"
            headers = self.headers_for(s)

            total = len(state.clips)
            done = state.n_done
            pending = state.pending()
            self.log.emit(
                f"{len(pending)} clips to classify ({done} already done) | "
                f"endpoint={s['endpoint']} model={s['model']} "
                f"mode={s['mode']} fps={s['fps']:g} thinking={s['thinking']} "
                f"concurrency={s['concurrency']}"
            )

            with (
                requests.Session() as session,
                cf.ThreadPoolExecutor(max_workers=s["concurrency"]) as ex,
            ):
                futs: dict = {}
                it = iter(pending)
                exhausted = False
                while True:
                    # Pump new work up to the concurrency cap.
                    while (
                        len(futs) < s["concurrency"]
                        and not self._stop_evt.is_set()
                        and not self._pause_evt.is_set()
                    ):
                        c = next(it, None)
                        if c is None:
                            exhausted = True
                            break
                        futs[
                            ex.submit(
                                cc.classify_one,
                                session,
                                url,
                                headers,
                                ns,
                                system_prompt,
                                c,
                            )
                        ] = c
                    if not futs:
                        if exhausted or self._stop_evt.is_set():
                            break
                        # Paused with nothing in flight: persist + wait for
                        # resume/stop.
                        state.status = "paused"
                        state.save()
                        while (
                            not self._stop_evt.is_set()
                            and self._pause_evt.is_set()
                        ):
                            time.sleep(0.3)
                        if not self._stop_evt.is_set():
                            state.status = "running"
                            state.save()
                        continue
                    finished, _ = cf.wait(
                        list(futs), return_when=cf.FIRST_COMPLETED, timeout=0.5
                    )
                    for f in finished:
                        c = futs.pop(f)
                        rec = f.result()
                        state.results[clip_key(c)] = rec
                        state.save()
                        done += 1
                        labels = {True: "YES", False: "no ", None: "?   "}
                        label = labels[rec["is_curling_throw"]]
                        conf = (
                            f" conf={rec['confidence']}"
                            if rec["confidence"] is not None
                            else ""
                        )
                        err = (
                            f"  ERROR: {rec['error']}" if rec["error"] else ""
                        )
                        self.log.emit(
                            f"[{done}/{total}] {clip_key(c)} -> {label}{conf} "
                            f"{rec['latency_s']}s{err}"
                        )
                        self.progress.emit(done, total, clip_key(c), rec)

            # In-flight requests have drained (futs is empty here).
            if self._stop_evt.is_set():
                state.status = "paused"
            else:
                state.status = "done"
            state.save()

            out_path = None
            if state.status == "done":
                out_path = self._write_final_results()
                self.log.emit(f"results -> {out_path}")
            summary = {
                "status": state.status,
                "n_done": state.n_done,
                "total": total,
                "out_path": str(out_path) if out_path else None,
            }
            self.status_changed.emit(state.status)
            self.batch_finished.emit(summary)
        except Exception as e:  # noqa: BLE001
            # QThread boundary: record the batch as paused so it stays
            # resumable, and surface the error via signals.
            state.status = "paused"
            state.save()
            self.log.emit(f"batch aborted: {e}")
            self.status_changed.emit("paused")
            self.batch_finished.emit({"status": "aborted", "error": str(e)})
