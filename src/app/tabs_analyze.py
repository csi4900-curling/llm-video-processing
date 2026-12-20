"""Analyze tab: classify clips via the local endpoint, in pausable batches.

Top pane:    input (run dir + clip-set picker + clip selection), server &
             model, settings, existing-batch table, Start / Pause / Resume,
             progress + log. The clip set can be the run's original video
             clips or one of the frame-only sets (condensed/,
             cut_clips_final/, cut_clips_merged_beta/); input modes are
             frames, video, or sheet (one contact-sheet image per clip).
Bottom pane: split-view clip/frame browser with labeling (see pane_browse.py).
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from PySide6.QtCore import QProcess, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QDialog,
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
from app.batch import (
    BATCHES_DIRNAME,
    BatchState,
    BatchWorker,
    clip_key,
    format_duration,
    list_batches,
    load_batch,
)
from app.pane_browse import BrowsePane


# fastapi/uvicorn/httpx are main deps, but a partial venv is still possible.
# gpu_lb.py sys.exits at import time when they are missing, so a broken
# install surfaces as SystemExit, not ImportError.
try:
    from gpu_lb import local_gguf_models
except SystemExit:
    local_gguf_models = None

SRC_DIR = Path(__file__).resolve().parents[1]
GPU_LB_SCRIPT = SRC_DIR / "gpu_lb.py"


def build_balancer_command(
    model: str, gpus: str, context: int, port: int
) -> list[str]:
    """Command line the Start balancer button runs (gpu_lb.py as a child)."""
    return [
        sys.executable,
        str(GPU_LB_SCRIPT),
        "--model",
        model,
        "--gpus",
        gpus,
        "--max-seq-length",
        str(context),
        "--port",
        str(port),
    ]


class _BalancerDialog(QDialog):
    """Settings dialog mirroring gpu_lb.py's flags plus its model picker."""

    def __init__(self, parent: QWidget | None = None) -> None:
        """Build model/GPUs/context/port fields; model list from the cache."""
        super().__init__(parent)
        self.setWindowTitle("Start load balancer")
        form = QFormLayout(self)
        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        self.model_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.model_combo.setPlaceholderText("pick a model or type a repo id")
        refresh = QPushButton("Refresh")
        refresh.setToolTip("Re-scan the HuggingFace cache for GGUF models")
        refresh.clicked.connect(self._rescan)
        row = QHBoxLayout()
        row.addWidget(self.model_combo, 1)
        row.addWidget(refresh)
        form.addRow("Model", row)
        self._rescan()
        self.gpus_edit = QLineEdit("0,1")
        form.addRow("GPUs", self.gpus_edit)
        self.context_spin = QSpinBox()
        self.context_spin.setRange(0, 1_048_576)
        self.context_spin.setSpecialValueText("auto (model default)")
        self.context_spin.setValue(32768)
        form.addRow("Context", self.context_spin)
        self.port_spin = QSpinBox()
        self.port_spin.setRange(1024, 65535)
        self.port_spin.setValue(8000)
        form.addRow("Port", self.port_spin)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        start_btn = QPushButton("Start")
        start_btn.clicked.connect(self.accept)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        buttons.addWidget(start_btn)
        buttons.addWidget(cancel_btn)
        form.addRow(buttons)

    def _rescan(self) -> None:
        """Refill the model combo from the cache, keeping typed text."""
        current = self.model_combo.currentText().strip()
        self.model_combo.clear()
        if local_gguf_models is not None:
            for m in local_gguf_models():
                self.model_combo.addItem(m)
        # blank start: serving the wrong model must not be one click away
        self.model_combo.setCurrentIndex(-1)
        if current:
            self.model_combo.setEditText(current)

    def values(self) -> tuple[str, str, int, int]:
        """The dialog's (model, gpus, context, port) selection."""
        return (
            self.model_combo.currentText().strip(),
            self.gpus_edit.text().strip() or "0,1",
            self.context_spin.value(),
            self.port_spin.value(),
        )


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
        self._frames_only = False
        self._suppress_load = False  # while the set picker is being nudged
        self._lb_proc: QProcess | None = None
        app = QApplication.instance()
        if app is not None:
            # closing the GUI must not orphan the replicas
            app.aboutToQuit.connect(self._stop_balancer)

        # top pane, left column: server + settings + input
        server_grp = QGroupBox("Server & model")
        srv_form = QFormLayout(server_grp)
        self.backend_combo = QComboBox()
        self.backend_combo.addItem("OpenAI-compatible (local)", "openai")
        self.backend_combo.addItem("Gemini (Google AI Studio)", "gemini")
        self.backend_combo.currentIndexChanged.connect(
            self._on_backend_changed
        )
        srv_form.addRow("Backend", self.backend_combo)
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
        refresh_btn.setToolTip(
            "Fetch the full model list from the server (network request)"
        )
        refresh_btn.clicked.connect(self._refresh_models)
        model_row.addWidget(self.model_combo, 1)
        model_row.addWidget(refresh_btn)
        srv_form.addRow("Model", model_row)
        self.balancer_btn = QPushButton("Start balancer")
        self.balancer_btn.setToolTip(
            "Run gpu_lb.py as a child process: one GGUF replica per GPU "
            "behind one load-balanced endpoint"
        )
        self.balancer_btn.clicked.connect(self._on_balancer_clicked)
        srv_form.addRow("Balancer", self.balancer_btn)

        settings_grp = QGroupBox("Settings (CLI defaults)")
        set_grid = QGridLayout(settings_grp)

        self.mode_combo = QComboBox()
        # sheet first: preprocessed runs ship with a contact sheet per clip
        self.mode_combo.addItems(["sheet", "frames", "video"])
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
        self.conc_spin.setValue(4)
        self.conc_spin.setToolTip(
            "Clips in flight at once; a finishing clip is replaced "
            "immediately. A load balancer spreads them across replicas."
        )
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

        self.source_combo = QComboBox()
        self.source_combo.addItem("run dir (original clips)", "")
        self.source_combo.addItem("condensed/", "condensed")
        self.source_combo.addItem(
            "cut_clips_final/ (default set)", "cut_clips_final"
        )
        self.source_combo.addItem(
            "cut_clips_merged_beta/ (beta)", "cut_clips_merged_beta"
        )
        self.source_combo.currentIndexChanged.connect(self._load_run_dir)
        in_lay.addWidget(self.source_combo)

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
        self._batch_rows: list[dict] = []  # cached list_batches summaries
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
        self.del_batch_btn = QPushButton("Delete selected batch")
        self.dry_btn.clicked.connect(self._dry_run)
        self.start_btn.clicked.connect(self._start)
        self.pause_btn.clicked.connect(self._pause)
        self.resume_btn.clicked.connect(self._resume_selected)
        self.del_batch_btn.clicked.connect(self._delete_selected_batch)
        for b in (
            self.dry_btn,
            self.start_btn,
            self.pause_btn,
            self.resume_btn,
            self.del_batch_btn,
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

    def _apply_default_source(self, run_dir: Path) -> None:
        """Default the clip-set picker to cut_clips_final when it exists.

        A preprocessed run's throws live in cut_clips_final (c_NNN), so that
        is the set to review; runs without the set keep the original clips.
        The load trigger is suppressed — the caller loads once afterwards.
        """
        if not (run_dir / "cut_clips_final").is_dir():
            return
        idx = self.source_combo.findData("cut_clips_final")
        in_range = 0 <= idx < self.source_combo.count()
        if in_range and idx != self.source_combo.currentIndex():
            self._suppress_load = True
            try:
                self.source_combo.setCurrentIndex(idx)
            finally:
                self._suppress_load = False

    def set_run_dir_text(self, path: str, clip_source: str = "") -> None:
        """Set the run dir (and optional clip set) and load it.

        Cross-tab prefill after preprocessing selects cut_clips_final; with
        no explicit set, defaults to cut_clips_final when the run has one.
        """
        self.run_edit.setText(str(path))
        if not clip_source:
            self._apply_default_source(Path(path))
            self._load_run_dir()
            return
        idx = self.source_combo.findData(clip_source)
        if (
            0 <= idx < self.source_combo.count()
            and idx != self.source_combo.currentIndex()
        ):
            self.source_combo.setCurrentIndex(idx)  # triggers _load_run_dir
        else:
            self._load_run_dir()

    def _pick_run_dir(self) -> None:
        """Open a directory dialog for the run dir (defaults to runs/)."""
        start = vpc.picker_start_dir(
            self.run_edit.text(), for_file=False, fallback=vpc.RUNS_DIR
        )
        d = QFileDialog.getExistingDirectory(self, "Select run dir", start)
        if d:
            self.run_edit.setText(d)
            self._apply_default_source(Path(d))
            self._load_run_dir()

    def current_run_dir(self) -> Path | None:
        """The run dir from the text field, or None if not a directory."""
        p = Path(self.run_edit.text().strip()).expanduser()
        return p if p.is_dir() else None

    def _discover_clips(self, run_dir: Path) -> tuple[list[Path], bool]:
        """Clips for the selected clip set; returns (clips, frames_only).

        The original clips are video files anywhere under the run dir; a
        clip set is the subdirs of <run>/<set>/ that contain frame_*.jpg.
        """
        name = self.source_combo.currentData() or ""
        if not name:
            return vpc.find_videos(run_dir), False
        set_dir = run_dir / name
        clips = (
            sorted(
                d
                for d in set_dir.iterdir()
                if d.is_dir() and vpc.find_frames(d)
            )
            if set_dir.is_dir()
            else []
        )
        return clips, True

    def _load_run_dir(self) -> None:
        """Rebuild the clip list, batches and browse pane for the run dir."""
        if self._suppress_load:
            return  # programmatic set-picker nudge; the caller loads
        run_dir = self.current_run_dir()
        if run_dir is None:
            self.clip_list.clear()
            self._clips_all = []
            self._frames_only = False
            self.clip_count_label.setText("no valid run dir")
            self.batch_table.setRowCount(0)
            self.browse_pane.set_run_dir(None)
            return
        self._clips_all, frames_only = self._discover_clips(run_dir)
        self._frames_only = frames_only
        self.clip_list.clear()
        for c in self._clips_all:
            item = QTreeWidgetItem([clip_key(c)])
            item.setCheckState(0, Qt.CheckState.Checked)
            item.setData(0, Qt.ItemDataRole.UserRole, str(c))
            self.clip_list.addTopLevelItem(item)
        if frames_only and not self._clips_all:
            name = self.source_combo.currentData() or ""
            self.clip_count_label.setText(f"no {name}/ set found in run dir")
        elif frames_only:
            self.clip_count_label.setText(
                f"{len(self._clips_all)} clips found "
                "(frame-only set — use frames or sheet input mode)"
            )
        else:
            self.clip_count_label.setText(
                f"{len(self._clips_all)} clips found"
            )
        self._refresh_batches()
        self.browse_pane.set_run_dir(run_dir, self.source_combo.currentData())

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

    # -- backend / model list ------------------------------------------

    def _on_backend_changed(self, _index: int) -> None:
        """Swap endpoint/model/key hints when the backend changes.

        A field is only touched while it still holds the other backend's
        default (or is blank), so a user's custom value is never clobbered.
        """
        gemini = self.backend_combo.currentData() == "gemini"
        ep = self.endpoint_edit.text().strip()
        if gemini:
            if not ep or ep == cc.DEFAULT_ENDPOINT:
                self.endpoint_edit.setText(cc.GEMINI_ENDPOINT)
            self.key_edit.setPlaceholderText("blank = $GEMINI_API_KEY or .env")
            self.model_combo.setPlaceholderText(
                f"blank = {cc.GEMINI_DEFAULT_MODEL}"
            )
            # Show the known free-tier models without a network request; the
            # Refresh button fetches the full live list on demand. Only touch
            # the combo while it doesn't already hold Gemini models, so a
            # prior static fill or live fetch (or typed value) is preserved.
            items = [
                self.model_combo.itemText(i)
                for i in range(self.model_combo.count())
            ]
            if not any(i in cc.GEMINI_MODELS for i in items):
                self._populate_model_combo(
                    cc.GEMINI_MODELS, cc.GEMINI_DEFAULT_MODEL
                )
        else:
            if not ep or ep == cc.GEMINI_ENDPOINT:
                self.endpoint_edit.setText(cc.DEFAULT_ENDPOINT)
            self.key_edit.setPlaceholderText("blank = $OPENAI_API_KEY or .env")
            self.model_combo.setPlaceholderText(
                "blank = currently loaded model on server"
            )

    def _populate_model_combo(
        self, ids: list[str] | tuple[str, ...], default: str | None
    ) -> None:
        """Refill the model combo, preserving current text if possible.

        No signals are wired here, so a plain clear/re-add is safe.
        """
        current = self.model_combo.currentText().strip()
        self.model_combo.clear()
        for i in ids:
            self.model_combo.addItem(i)
        target = current or default or ""
        idx = self.model_combo.findText(target) if target else -1
        if idx >= 0:
            self.model_combo.setCurrentIndex(idx)
        elif current:
            self.model_combo.setEditText(current)

    def _refresh_models(self) -> None:
        """Fetch the active backend's FULL model list (network) and refill."""
        backend = self.backend_combo.currentData() or "openai"
        key_text = self.key_edit.text().strip() or None
        if backend == "gemini":
            endpoint = self.endpoint_edit.text().strip() or cc.GEMINI_ENDPOINT
            ids = cc.detect_gemini_models(
                endpoint, cc.resolve_gemini_key(key_text)
            )
            label = f"Gemini models on {endpoint}"
            default_model: str | None = cc.GEMINI_DEFAULT_MODEL
        else:
            endpoint = self.endpoint_edit.text().strip() or cc.DEFAULT_ENDPOINT
            headers = BatchWorker.headers_for({"api_key": key_text})
            ids = cc.detect_loaded_model(endpoint, headers)
            label = f"models on {endpoint}"
            default_model = None
        self._populate_model_combo(ids, default_model)
        model_list = ", ".join(ids) if ids else "(none)"
        self._log(f"{label}: {model_list}")

    # -- gpu_lb launcher --------------------------------------------------

    def _on_balancer_clicked(self) -> None:
        """Stop a running balancer, or ask for settings and start one."""
        if (
            self._lb_proc is not None
            and self._lb_proc.state() == QProcess.ProcessState.Running
        ):
            self._stop_balancer()
            return
        if local_gguf_models is None:
            QMessageBox.warning(
                self,
                "Balancer deps missing",
                "The load balancer needs fastapi, uvicorn and httpx:\n\n"
                "    uv sync --all-extras\n",
            )
            return
        dlg = _BalancerDialog(self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        model, gpus, context, port = dlg.values()
        if not model:
            QMessageBox.warning(self, "No model", "Pick a model first.")
            return
        self._start_balancer(
            build_balancer_command(model, gpus, context, port), port
        )

    def _start_balancer(self, cmd: list[str], port: int) -> None:
        """Run gpu_lb.py as a child process and mirror it into the log."""
        self._log("[balancer] " + " ".join(cmd))
        proc = QProcess(self)
        proc.setProgram(cmd[0])
        proc.setArguments(cmd[1:])
        proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        proc.readyReadStandardOutput.connect(self._on_lb_output)
        proc.finished.connect(self._on_lb_finished)
        self._lb_proc = proc
        proc.start()
        self.endpoint_edit.setText(f"http://127.0.0.1:{port}/v1")
        self.balancer_btn.setText("Stop balancer")

    def _on_lb_output(self) -> None:
        """Drain the balancer's stdout into the log view."""
        proc = self._lb_proc
        if proc is None:
            return
        text = bytes(proc.readAllStandardOutput().data()).decode(
            "utf-8", "replace"
        )
        for line in text.splitlines():
            if line.strip():
                self._log(f"[balancer] {line}")

    def _on_lb_finished(
        self, exit_code: int, _status: QProcess.ExitStatus
    ) -> None:
        """Log the balancer's exit and hand the button back."""
        self._log(f"[balancer] exited (code {exit_code})")
        self.balancer_btn.setText("Start balancer")

    def _stop_balancer(self) -> None:
        """SIGTERM the balancer; it tears its replicas down on exit."""
        proc = self._lb_proc
        if proc is None or proc.state() != QProcess.ProcessState.Running:
            return
        self._log("[balancer] stopping...")
        proc.terminate()
        if not proc.waitForFinished(30_000):
            self._log("[balancer] did not stop in time; killing")
            proc.kill()
            proc.waitForFinished(5_000)
        self.balancer_btn.setText("Start balancer")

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
        if self._frames_only and self.mode_combo.currentText() == "video":
            QMessageBox.warning(
                self,
                "Video mode unavailable",
                "The selected clip set has no video files — use the frames "
                "or sheet input mode.",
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
        backend = self.backend_combo.currentData() or "openai"
        if backend == "gemini":
            ep_default = cc.GEMINI_ENDPOINT
            model_default = cc.GEMINI_DEFAULT_MODEL
        else:
            ep_default = cc.DEFAULT_ENDPOINT
            model_default = None
        settings = {
            "backend": backend,
            "endpoint": self.endpoint_edit.text().strip() or ep_default,
            "model": self.model_combo.currentText().strip() or model_default,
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
        self._batch_rows = rows
        self.batch_table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            status = row["status"]
            if status == "done" and row.get("n_pending"):
                status += f" ({row['n_pending']} errored)"
            texts = [
                row["id"],
                status,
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
        """Mirror the selected batch into the browse pane and clip source."""
        batch_id, _status = self._selected_batch_row()
        # source first: a source change reloads the browse pane, which
        # resets its batch pick, so the pick must be applied afterwards
        self._sync_source_to_batch(batch_id)
        self.browse_pane.set_batch_id(batch_id)

    def _sync_source_to_batch(self, batch_id: str | None) -> None:
        """Point the clip source combo at the selected batch's clip set."""
        if batch_id is None:
            return
        clip_set = ""
        for row in self._batch_rows:
            if row.get("id") == batch_id:
                clip_set = row.get("clip_set") or ""
                break
        target = self.source_combo.findData(clip_set)
        target = max(target, 0)
        if target != self.source_combo.currentIndex():
            self.source_combo.setCurrentIndex(target)

    def _update_action_buttons(self) -> None:
        """Enable/disable Pause and Resume from the current state.

        Pause needs a live running worker. Resume works on a paused live
        batch, or on a selected row left over from an earlier session —
        status 'paused' (clean stop) or 'running' (app closed mid-batch).
        A 'done' batch that still holds errored clips (transient 5xx that
        outlasted the retry passes) is resumable too, so one 503 never
        costs a full re-run.
        """
        worker = self._worker
        running = worker is not None and worker.isRunning()
        paused = running and self._paused
        self.pause_btn.setEnabled(running and not paused)
        _bid, status = self._selected_batch_row()
        r = self.batch_table.currentRow()
        errored_done = (
            (status or "").startswith("done")
            and 0 <= r < len(self._batch_rows)
            and self._batch_rows[r].get("n_pending", 0) > 0
        )
        resumable = status in ("paused", "running") or errored_done
        self.resume_btn.setEnabled(paused or (not running and resumable))
        self.del_batch_btn.setEnabled(r >= 0)

    def _delete_selected_batch(self) -> None:
        """Delete the selected batch's state and overrides, after asking."""
        batch_id, _status = self._selected_batch_row()
        run_dir = self.current_run_dir()
        if batch_id is None or run_dir is None:
            return
        ans = QMessageBox.question(
            self,
            "Delete batch",
            f"Delete batch {batch_id} and its overrides? "
            "The clips and results files stay on disk.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        bdir = run_dir / BATCHES_DIRNAME
        for suffix in (".json", ".overrides.json"):
            p = bdir / f"{batch_id}{suffix}"
            if p.is_file():
                p.unlink()
        self.browse_pane.set_batch_id(None)
        self._refresh_batches()
        self.browse_pane.refresh_results(force=True)
        self._update_action_buttons()

    # -- actions --------------------------------------------------------

    def _dry_run(self) -> None:
        """Log the resolved settings for the selected clips (send nothing)."""
        settings, clips = self._collect_settings()
        if settings is None or clips is None:
            return
        backend = settings["backend"]
        model = settings["model"]
        source = "flag"
        if not model:
            if backend == "gemini":
                model = cc.GEMINI_DEFAULT_MODEL
                source = f"default ({cc.GEMINI_DEFAULT_MODEL})"
            else:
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
                "backend": backend,
                "endpoint": settings["endpoint"],
                "model": model,
                "model_source": source,
                "mode": settings["mode"],
                "fps": settings["fps"],
                "temperature": settings["temperature"],
                "max_tokens": cc.resolved_max_tokens(ns),
                "thinking_level": settings["thinking"],
                **(
                    {"chat_template_kwargs": ct_kwargs}
                    if backend == "openai" and ct_kwargs
                    else {}
                ),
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
        elapsed = summary.get("elapsed_s")
        took = f" in {format_duration(elapsed)}" if elapsed else ""
        if summary.get("status") == "done":
            n_done = summary["n_done"]
            total = summary["total"]
            self._log(
                f"batch complete: {n_done}/{total} clips{took} — "
                f"results written."
            )
        elif summary.get("status") == "paused":
            n_done = summary.get("n_done", "?")
            total = summary.get("total", "?")
            self._log(
                f"batch stopped: {n_done}/{total} clips done{took} — "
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
