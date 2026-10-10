"""Analyze tab: classify clips via the local endpoint, in pausable batches.

Top pane:    input (run dir + clip selection), server & model, settings,
             existing-batch table, Start / Pause / Resume, progress + log.
Bottom pane: split-view clip/frame browser with labeling (see pane_browse.py).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

import classify_curling as cc
import vp_common as vpc
from app.batch import BatchState, BatchWorker, list_batches, load_batch
from app.pane_browse import BrowsePane


class AnalyzeTab(QWidget):
    """Classify a run dir's clips via the local endpoint.

    Batches pause/resume across sessions (state in <run dir>/gui_batches/);
    the bottom pane is the shared clip/frame browser with labeling.
    """

    batch_finished = Signal(str)  # run dir, for cross-tab prefill

    def __init__(self, parent: QWidget | None = None) -> None:
        """Build the tab UI; no run dir or model state is loaded yet."""
        super().__init__(parent)
        self._worker: BatchWorker | None = None
        self._paused = False
        self._clips_all: list[Path] = []

        # top pane, left column: server + settings + input
        server_grp = QGroupBox("Server & model")
        srv_form = QFormLayout(server_grp)
        self.endpoint_edit = QLineEdit(cc.DEFAULT_ENDPOINT)
        srv_form.addRow("Endpoint", self.endpoint_edit)
        self.key_edit = QLineEdit()
        self.key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.key_edit.setPlaceholderText("blank = $OPENAI_API_KEY or .env")
        srv_form.addRow("API key", self.key_edit)
        model_row = QHBoxLayout()
        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        self.model_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.model_combo.setPlaceholderText(
            "blank = currently loaded model on server"
        )
        refresh_btn = QPushButton("Refresh")
        refresh_btn.clicked.connect(self._refresh_models)
        model_row.addWidget(self.model_combo, 1)
        model_row.addWidget(refresh_btn)
        srv_form.addRow("Model", model_row)

        settings_grp = QGroupBox("Settings (CLI defaults)")
        set_grid = QGridLayout(settings_grp)

        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["frames", "video"])
        self.fps_spin = QDoubleSpinBox()
        self.fps_spin.setRange(0.1, 30.0)
        self.fps_spin.setSingleStep(0.5)
        self.fps_spin.setValue(1.0)
        self.jpeg_spin = QSpinBox()
        self.jpeg_spin.setRange(2, 31)
        self.jpeg_spin.setValue(4)
        self.maxtok_spin = QSpinBox()
        self.maxtok_spin.setRange(0, 1_000_000)
        self.maxtok_spin.setValue(0)
        self.maxtok_spin.setSpecialValueText("uncapped")
        self.temp_edit = QLineEdit()
        self.temp_edit.setPlaceholderText("omit = server default")
        self.thinking_combo = QComboBox()
        self.thinking_combo.addItems(["on", "off"])
        self.conc_spin = QSpinBox()
        self.conc_spin.setRange(1, 64)
        self.conc_spin.setValue(1)
        self.timeout_spin = QDoubleSpinBox()
        self.timeout_spin.setRange(5.0, 3600.0)
        self.timeout_spin.setValue(300.0)
        self.retries_spin = QSpinBox()
        self.retries_spin.setRange(0, 20)
        self.retries_spin.setValue(3)
        # two columns of (label, field) pairs to keep the group compact
        set_grid.addWidget(QLabel("Input mode"), 0, 0)
        set_grid.addWidget(self.mode_combo, 0, 1)
        set_grid.addWidget(QLabel("Target fps"), 0, 2)
        set_grid.addWidget(self.fps_spin, 0, 3)
        set_grid.addWidget(QLabel("JPEG q (extracted frames)"), 1, 0)
        set_grid.addWidget(self.jpeg_spin, 1, 1)
        set_grid.addWidget(QLabel("Max tokens"), 1, 2)
        set_grid.addWidget(self.maxtok_spin, 1, 3)
        set_grid.addWidget(QLabel("Temperature"), 2, 0)
        set_grid.addWidget(self.temp_edit, 2, 1)
        set_grid.addWidget(QLabel("Thinking"), 2, 2)
        set_grid.addWidget(self.thinking_combo, 2, 3)
        set_grid.addWidget(QLabel("Concurrency"), 3, 0)
        set_grid.addWidget(self.conc_spin, 3, 1)
        set_grid.addWidget(QLabel("Timeout (s)"), 3, 2)
        set_grid.addWidget(self.timeout_spin, 3, 3)
        set_grid.addWidget(QLabel("Retries"), 4, 0)
        set_grid.addWidget(self.retries_spin, 4, 1)

        self.extra_edit = QLineEdit()
        self.extra_edit.setPlaceholderText(
            'e.g. {"top_p": 0.9} (raw JSON, optional)'
        )
        set_grid.addWidget(QLabel("Extra body"), 5, 0)
        set_grid.addWidget(self.extra_edit, 5, 1, 1, 3)

        # prompt combo shows the file name only; the full path is item data
        self.prompt_combo = QComboBox()
        self.prompt_combo.setEditable(True)
        prompts_dir = vpc.PROMPTS_DIR
        default_idx = -1
        if prompts_dir.is_dir():
            for p in sorted(prompts_dir.glob("*.md")):
                self.prompt_combo.addItem(p.name, str(p))
                if str(p) == str(cc.DEFAULT_PROMPT_FILE):
                    default_idx = self.prompt_combo.count() - 1
        if default_idx >= 0:
            self.prompt_combo.setCurrentIndex(default_idx)
        else:
            self.prompt_combo.setEditText(str(cc.DEFAULT_PROMPT_FILE))
        prompt_browse = QPushButton("Browse...")
        prompt_browse.clicked.connect(self._pick_prompt)
        set_grid.addWidget(QLabel("System prompt"), 6, 0)
        set_grid.addWidget(self.prompt_combo, 6, 1)
        set_grid.addWidget(prompt_browse, 6, 2, 1, 2)

        input_grp = QGroupBox("Input")
        in_lay = QVBoxLayout(input_grp)
        run_row = QHBoxLayout()
        self.run_edit = QLineEdit()
        self.run_edit.setPlaceholderText(
            "preprocessing run dir (folder of clip_NNN/)"
        )
        pick_run = QPushButton("Browse...")
        pick_run.clicked.connect(self._pick_run_dir)
        run_row.addWidget(self.run_edit, 1)
        run_row.addWidget(pick_run)
        in_lay.addLayout(run_row)

        self.clip_count_label = QLabel("no run dir selected")
        in_lay.addWidget(self.clip_count_label)

        self.clip_list = QTreeWidget()
        self.clip_list.setHeaderLabels(["Clip"])
        self.clip_list.setRootIsDecorated(False)
        self.clip_list.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection
        )
        in_lay.addWidget(self.clip_list, 1)

        sel_row = QHBoxLayout()
        for text, slot in [
            ("All", lambda: self._set_all(checked=True)),
            ("None", lambda: self._set_all(checked=False)),
            ("Invert", self._invert_selection),
        ]:
            b = QPushButton(text)
            b.clicked.connect(slot)
            sel_row.addWidget(b)
        sel_row.addStretch(1)
        in_lay.addLayout(sel_row)

        left_col = QVBoxLayout()
        left_col.addWidget(server_grp)
        left_col.addWidget(settings_grp)
        left_col.addWidget(input_grp, 1)
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_container = QWidget()
        left_container.setLayout(left_col)
        left_scroll.setWidget(left_container)

        # top pane, right column: batches + log
        batch_grp = QGroupBox("Batches (pause / resume across sessions)")
        b_lay = QVBoxLayout(batch_grp)
        self.batch_table = QTableWidget(0, 5)
        self.batch_table.setHorizontalHeaderLabels(
            ["Batch", "Status", "Progress", "Model", "Updated"]
        )
        self.batch_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self.batch_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.batch_table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        self.batch_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self.batch_table.itemSelectionChanged.connect(
            self._update_action_buttons
        )
        # the browse pane shows the selected batch's effective verdicts
        self.batch_table.itemSelectionChanged.connect(
            self._on_batch_row_selected
        )
        b_lay.addWidget(self.batch_table, 1)

        btn_row = QHBoxLayout()
        self.dry_btn = QPushButton("Dry run")
        self.start_btn = QPushButton("Start")
        self.pause_btn = QPushButton("Pause")
        self.resume_btn = QPushButton("Resume selected")
        self.dry_btn.clicked.connect(self._dry_run)
        self.start_btn.clicked.connect(self._start)
        self.pause_btn.clicked.connect(self._pause)
        self.resume_btn.clicked.connect(self._resume_selected)
        for b in (
            self.dry_btn,
            self.start_btn,
            self.pause_btn,
            self.resume_btn,
        ):
            btn_row.addWidget(b)
        btn_row.addStretch(1)
        b_lay.addLayout(btn_row)

        self.progress = QProgressBar()
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        right_col = QVBoxLayout()
        right_col.addWidget(batch_grp, 1)
        right_col.addWidget(self.progress)
        right_col.addWidget(self.log_view, 2)

        top_split = QSplitter(Qt.Orientation.Horizontal)
        top_split.addWidget(left_scroll)
        right_wrap = QWidget()
        right_wrap.setLayout(right_col)
        top_split.addWidget(right_wrap)
        top_split.setSizes([560, 700])

        # bottom pane: browse & label
        self.browse_pane = BrowsePane()

        outer = QSplitter(Qt.Orientation.Vertical)
        outer.addWidget(top_split)
        outer.addWidget(self.browse_pane)
        outer.setSizes([430, 520])

        lay = QVBoxLayout(self)
        lay.addWidget(outer, 1)

        self._update_action_buttons()

    # -- input -------------------------------------------------------

    def _log(self, msg: str) -> None:
        """Append a line to the log view."""
        self.log_view.appendPlainText(msg)

    def set_run_dir_text(self, path: str) -> None:
        """Set the run dir text field and load it (cross-tab prefill)."""
        self.run_edit.setText(str(path))
        self._load_run_dir()

    def _pick_run_dir(self) -> None:
        """Open a directory dialog for the run dir (defaults to runs/)."""
        start = vpc.picker_start_dir(
            self.run_edit.text(), for_file=False, fallback=vpc.RUNS_DIR
        )
        d = QFileDialog.getExistingDirectory(self, "Select run dir", start)
        if d:
            self.run_edit.setText(d)
            self._load_run_dir()

    def current_run_dir(self) -> Path | None:
        """The run dir from the text field, or None if not a directory."""
        p = Path(self.run_edit.text().strip()).expanduser()
        return p if p.is_dir() else None

    def _load_run_dir(self) -> None:
        """Rebuild the clip list, batches and browse pane for the run dir."""
        run_dir = self.current_run_dir()
        if run_dir is None:
            self.clip_list.clear()
            self._clips_all = []
            self.clip_count_label.setText("no valid run dir")
            self.batch_table.setRowCount(0)
            self.browse_pane.set_run_dir(None)
            return
        self._clips_all = vpc.find_videos(run_dir)
        self.clip_list.clear()
        for c in self._clips_all:
            item = QTreeWidgetItem([c.parent.name])
            item.setCheckState(0, Qt.CheckState.Checked)
            item.setData(0, Qt.ItemDataRole.UserRole, str(c))
            self.clip_list.addTopLevelItem(item)
        self.clip_count_label.setText(f"{len(self._clips_all)} clips found")
        self._refresh_batches()
        self.browse_pane.set_run_dir(run_dir)

    def _checked_clips(self) -> list[Path]:
        """The clips whose rows are checked, in list order."""
        out: list[Path] = []
        for i in range(self.clip_list.topLevelItemCount()):
            item = self.clip_list.topLevelItem(i)
            if (
                item is not None
                and item.checkState(0) == Qt.CheckState.Checked
            ):
                out.append(Path(item.data(0, Qt.ItemDataRole.UserRole)))
        return out

    def _set_all(self, *, checked: bool) -> None:
        """Check or uncheck every clip row."""
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        for i in range(self.clip_list.topLevelItemCount()):
            item = self.clip_list.topLevelItem(i)
            if item is not None:
                item.setCheckState(0, state)

    def _invert_selection(self) -> None:
        """Invert the check state of every clip row."""
        for i in range(self.clip_list.topLevelItemCount()):
            item = self.clip_list.topLevelItem(i)
            if item is None:
                continue
            new_state = (
                Qt.CheckState.Unchecked
                if item.checkState(0) == Qt.CheckState.Checked
                else Qt.CheckState.Checked
            )
            item.setCheckState(0, new_state)

    # -- model list ----------------------------------------------------

    def _refresh_models(self) -> None:
        """Query the endpoint's /models and refill the model combo."""
        endpoint = self.endpoint_edit.text().strip() or cc.DEFAULT_ENDPOINT
        headers = BatchWorker.headers_for(
            {"api_key": self.key_edit.text().strip() or None}
        )
        ids = cc.detect_loaded_model(endpoint, headers)
        current = self.model_combo.currentText().strip()
        # no signals on this combo, so a plain clear/re-add is safe
        self.model_combo.clear()
        for i in ids:
            self.model_combo.addItem(i)
        if current:
            idx = self.model_combo.findText(current)
            self.model_combo.setCurrentIndex(idx if idx >= 0 else -1)
            if idx < 0:
                self.model_combo.setEditText(current)
        model_list = ", ".join(ids) if ids else "(none loaded)"
        self._log(f"models on {endpoint}: {model_list}")

    def _pick_prompt(self) -> None:
        """Open a file dialog for the system prompt file."""
        p, _ = QFileDialog.getOpenFileName(
            self,
            "Select system prompt file",
            str(vpc.PROMPTS_DIR),
            "Markdown (*.md);;Text (*.txt);;All files (*)",
        )
        if p:
            self.prompt_combo.setEditText(p)

    # -- settings -------------------------------------------------------

    def _collect_settings(self) -> tuple[dict | None, list[Path] | None]:
        """Validate the inputs and build (settings dict, selected clips)."""
        run_dir = self.current_run_dir()
        if run_dir is None:
            QMessageBox.warning(
                self, "No run dir", "Pick a valid preprocessing run dir first."
            )
            return None, None
        clips = self._checked_clips()
        if not clips:
            QMessageBox.warning(
                self, "No clips", "Check at least one clip to classify."
            )
            return None, None

        temperature = None
        t = self.temp_edit.text().strip()
        if t:
            try:
                temperature = float(t)
            except ValueError:
                QMessageBox.warning(
                    self, "Bad temperature", f"Not a number: {t!r}"
                )
                return None, None

        extra_body = None
        e = self.extra_edit.text().strip()
        if e:
            try:
                parsed = json.loads(e)
            except json.JSONDecodeError:
                parsed = None
            if not isinstance(parsed, dict):
                QMessageBox.warning(
                    self, "Bad extra body", f"Not a JSON object: {e!r}"
                )
                return None, None
            extra_body = e

        # combo shows file names; the full path is item data (custom text
        # passes through)
        prompt = (
            self.prompt_combo.currentData()
            or self.prompt_combo.currentText().strip()
            or str(cc.DEFAULT_PROMPT_FILE)
        )
        settings = {
            "endpoint": self.endpoint_edit.text().strip()
            or cc.DEFAULT_ENDPOINT,
            "model": self.model_combo.currentText().strip() or None,
            "api_key": self.key_edit.text().strip() or None,
            "mode": self.mode_combo.currentText(),
            "fps": self.fps_spin.value(),
            "jpeg_q": self.jpeg_spin.value(),
            "temperature": temperature,
            "max_tokens": self.maxtok_spin.value(),
            "thinking": self.thinking_combo.currentText(),
            "extra_body": extra_body,
            "concurrency": self.conc_spin.value(),
            "timeout": self.timeout_spin.value(),
            "retries": self.retries_spin.value(),
            "system_prompt": prompt,
        }
        return settings, clips

    # -- batches --------------------------------------------------------

    def _refresh_batches(self) -> None:
        """Rebuild the batch table from the run dir's stored batches."""
        run_dir = self.current_run_dir()
        rows = list_batches(run_dir) if run_dir else []
        self.batch_table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            texts = [
                row["id"],
                row["status"],
                f"{row['done']}/{row['total']}",
                row["model"] or "auto",
                row["updated_at"],
            ]
            for c, text in enumerate(texts):
                self.batch_table.setItem(r, c, QTableWidgetItem(str(text)))

    def _selected_batch_row(self) -> tuple[str | None, str | None]:
        """(batch id, status) of the selected table row, or (None, None)."""
        r = self.batch_table.currentRow()
        if r < 0:
            return None, None
        id_item = self.batch_table.item(r, 0)
        st_item = self.batch_table.item(r, 1)
        return (
            id_item.text() if id_item else None,
            st_item.text() if st_item else None,
        )

    def _on_batch_row_selected(self) -> None:
        """Mirror the selected batch into the browse pane's overrides."""
        batch_id, _status = self._selected_batch_row()
        self.browse_pane.set_batch_id(batch_id)

    def _update_action_buttons(self) -> None:
        """Enable/disable Pause and Resume from the current state.

        Pause needs a live running worker. Resume works on a paused live
        batch, or on a selected row left over from an earlier session —
        status 'paused' (clean stop) or 'running' (app closed mid-batch).
        """
        worker = self._worker
        running = worker is not None and worker.isRunning()
        paused = running and self._paused
        self.pause_btn.setEnabled(running and not paused)
        _bid, status = self._selected_batch_row()
        resumable = status in ("paused", "running")
        self.resume_btn.setEnabled(paused or (not running and resumable))

    # -- actions --------------------------------------------------------

    def _dry_run(self) -> None:
        """Log the resolved settings for the selected clips (send nothing)."""
        settings, clips = self._collect_settings()
        if settings is None or clips is None:
            return
        model = settings["model"]
        source = "flag"
        if not model:
            headers = BatchWorker.headers_for(settings)
            loaded = cc.detect_loaded_model(settings["endpoint"], headers)
            if loaded:
                model = loaded[0]
                source = f"loaded from server ({len(loaded)} loaded)"
            else:
                model = cc.DEFAULT_MODEL
                source = "default (no loaded model detected; fallback)"
        ct_kwargs, top = vpc.resolve_thinking(settings["thinking"])
        ns = BatchWorker.namespace_for({**settings, "model": model})
        dry = {
            "n_clips": len(clips),
            "clips": [str(c) for c in clips],
            "settings": {
                "endpoint": settings["endpoint"],
                "model": model,
                "model_source": source,
                "mode": settings["mode"],
                "fps": settings["fps"],
                "temperature": settings["temperature"],
                "max_tokens": cc.resolved_max_tokens(ns),
                "thinking_level": settings["thinking"],
                "chat_template_kwargs": ct_kwargs,
                **top,
                "concurrency": settings["concurrency"],
                "system_prompt_file": str(settings["system_prompt"]),
            },
        }
        self._log(json.dumps(dry, indent=2))

    def _start(self) -> None:
        """Create a new batch state and start the classification worker."""
        if self._worker is not None and self._worker.isRunning():
            QMessageBox.information(
                self,
                "Already running",
                "A batch is already running — pause or wait for it.",
            )
            return
        settings, clips = self._collect_settings()
        if settings is None or clips is None:
            return
        run_dir = self.current_run_dir()
        if run_dir is None:  # _collect_settings already warned about this
            return
        slug = (settings["model"] or "auto").replace("/", "_")
        batch_id = (
            f"{slug}_{settings['thinking']}_{datetime.now(UTC):%Y%m%d_%H%M%S}"
        )
        state = BatchState(batch_id, run_dir, settings, clips)
        i = 1
        while state.path.exists():
            state.id = f"{batch_id}_{i}"
            i += 1
        state.save()

        self._run_worker(state)  # also refreshes the batch table
        self._log(f"--- batch {state.id}: {len(clips)} clips ---")

    def _resume_selected(self) -> None:
        """Resume a live paused batch, or a stored one from the batch table."""
        worker = self._worker
        if worker is not None and worker.isRunning():
            if self._paused:
                worker.resume()  # live batch paused in this session
                return
            QMessageBox.information(
                self,
                "Already running",
                "A batch is already running — pause or wait for it.",
            )
            return
        run_dir = self.current_run_dir()
        batch_id, _status = self._selected_batch_row()
        if run_dir is None or not batch_id:
            QMessageBox.warning(
                self, "No batch", "Select a batch row to resume."
            )
            return
        try:
            state = load_batch(run_dir, batch_id)
        except (FileNotFoundError, json.JSONDecodeError, KeyError) as e:
            QMessageBox.critical(self, "Cannot resume", str(e))
            return
        self._run_worker(state)
        remaining = len(state.pending())
        self._log(
            f"--- resuming batch {state.id}: {remaining} clips remaining ---"
        )

    def _pause(self) -> None:
        """Pause the live worker (in-flight requests finish first)."""
        if self._worker is not None and self._worker.isRunning():
            self._worker.pause()

    # -- worker ---------------------------------------------------------

    def _run_worker(self, state: BatchState) -> None:
        """Wire up and start a BatchWorker for the given batch state."""
        self._paused = False
        self._worker = BatchWorker(state)
        self._worker.log.connect(self._log)
        self._worker.progress.connect(self._on_progress)
        self._worker.status_changed.connect(self._on_status)
        self._worker.batch_finished.connect(self._on_batch_finished)
        self.start_btn.setEnabled(False)
        self.dry_btn.setEnabled(False)
        self.progress.setMaximum(max(1, len(state.clips)))
        self.progress.setValue(state.n_done)
        # a resumed batch's state file still says "paused" — flip it before the
        # table refresh so the row shows "running" immediately (and stays
        # resumable-as-"running" if the app dies mid-run)
        if state.status != "running":
            state.status = "running"
            state.save()
        self._refresh_batches()
        self._worker.start()
        self._update_action_buttons()  # after start(): Pause is live now

    def _on_progress(
        self, done: int, total: int, _name: str, _rec: dict
    ) -> None:
        """Update progress bar + batch row as each clip finishes."""
        self.progress.setMaximum(max(1, total))
        self.progress.setValue(done)
        self._update_running_row_progress(done, total)
        self.browse_pane.refresh_results()

    def _update_running_row_progress(self, done: int, total: int) -> None:
        """Update the running batch's Progress cell in place.

        No table rebuild, so the current row selection is preserved.
        """
        state = self._worker.state if self._worker is not None else None
        if state is None:
            return
        for r in range(self.batch_table.rowCount()):
            item = self.batch_table.item(r, 0)
            if item is not None and item.text() == state.id:
                self.batch_table.setItem(
                    r, 2, QTableWidgetItem(f"{done}/{total}")
                )
                return

    def _on_status(self, status: str) -> None:
        """Track the worker's pause state; refresh the row status + buttons."""
        self._paused = status == "paused"
        if self._worker is not None:
            # keep the table row honest on a live pause/resume (it would
            # otherwise stay "running" until the next full table rebuild)
            self._update_running_row_status(status)
        if self._worker is not None and self._worker.isRunning():
            self._update_action_buttons()

    def _update_running_row_status(self, status: str) -> None:
        """Update the running batch's Status cell in place (no rebuild)."""
        state = self._worker.state if self._worker is not None else None
        if state is None:
            return
        for r in range(self.batch_table.rowCount()):
            item = self.batch_table.item(r, 0)
            if item is not None and item.text() == state.id:
                self.batch_table.setItem(r, 1, QTableWidgetItem(status))
                return

    def _on_batch_finished(self, summary: dict) -> None:
        """Log the batch outcome and refresh table, browse pane and buttons."""
        self._paused = False
        self.start_btn.setEnabled(True)
        self.dry_btn.setEnabled(True)
        self.progress.setFormat("%p%")
        if summary.get("status") == "done":
            n_done = summary["n_done"]
            total = summary["total"]
            self._log(
                f"batch complete: {n_done}/{total} clips — results written."
            )
        elif summary.get("status") == "paused":
            n_done = summary.get("n_done", "?")
            total = summary.get("total", "?")
            self._log(
                f"batch stopped: {n_done}/{total} clips done — "
                f"resumable from the batch table."
            )
        else:
            self._log(f"batch aborted: {summary.get('error')}")
        self._refresh_batches()
        self._update_action_buttons()
        self.browse_pane.refresh_results(force=True)
        run_dir = self.current_run_dir()
        if run_dir is not None:
            self.batch_finished.emit(str(run_dir))

    def active_worker(self) -> BatchWorker | None:
        """The running batch worker, or None if none is running."""
        return (
            self._worker
            if self._worker is not None and self._worker.isRunning()
            else None
        )
