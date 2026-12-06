"""Watch tab: review the original video with all throws marked on a timeline.

Throws are defined by the *model's* verdict (not your personal labels), with
per-clip overrides applied on top — override a clip's verdict here and the
timeline, throw list and next/previous-throw navigation update immediately.
Overrides persist to <run dir>/overrides.json.

Throw timestamps come from the clip index: start = clip_index * clip_length
(clip_007 -> 7 x 5s = 35s). The clip length is read from run_info.json when
present (GUI-created run dirs), otherwise set it in the spin box. Results
keyed by c_NNN (the frame-only sets) are placed via the set's manifest.json
source_frames, so batch runs over cut_clips_final/ mark the timeline too —
and while such a batch is active ONLY its set's clips are shown; the
run dir's root-level original clips stay hidden (and vice versa).
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

import vp_common as vpc
from app.batch import (
    clip_index,
    clip_key,
    compute_metrics,
    effective_verdict,
    format_metrics,
    frame_set_intervals,
    latest_results_map,
    list_batches,
    load_batch,
    load_labels,
    load_overrides,
    now_iso,
    read_run_info,
    save_overrides,
)
from app.widgets import (
    MARKER_EXCLUDED,
    MARKER_OVERRIDDEN_YES,
    MARKER_THROW,
    ThrowTimeline,
    VideoPlayerWidget,
    fmt_time,
)


SEEK_STEP_MS = 5_000  # ←/→ seek step: one default clip


class WatchTab(QWidget):
    """Review the source video with model throws on a timeline.

    Per-clip verdict overrides are stored in <run dir>/overrides.json and
    update the timeline/table/navigation immediately (and notify the browse
    pane via overrides_changed).
    """

    overrides_changed = Signal()  # browse pane refreshes its model column

    def __init__(self, parent: QWidget | None = None) -> None:
        """Build the tab UI; nothing is loaded until Load is pressed."""
        super().__init__(parent)
        self._entries: list[dict] = []  # one per clip with a model result
        self._throws: list[dict] = []  # effective throws, sorted by start
        self._overrides: dict[str, dict] = {}
        self._batches: list[dict] = []  # batch summaries, newest first
        self._batch_id: str | None = None  # active batch (None = none)
        self._populating = False  # True while _setup_batches fills the combo
        # clip_key -> override button / table row
        self._row_btns: dict[str, QPushButton] = {}
        self._row_index: dict[str, int] = {}

        # -- top row: inputs --------------------------------------------
        row1 = QHBoxLayout()
        row1.addWidget(QLabel("Video"))
        self.video_edit = QLineEdit()
        pick_video = QPushButton("Browse...")
        pick_video.clicked.connect(self._pick_video)
        row1.addWidget(self.video_edit, 3)
        row1.addWidget(pick_video)
        row2 = QHBoxLayout()
        row2.addWidget(QLabel("Run dir"))
        self.run_edit = QLineEdit()
        pick_run = QPushButton("Browse...")
        pick_run.clicked.connect(self._pick_run_dir)
        row2.addWidget(self.run_edit, 3)
        row2.addWidget(pick_run)
        self.clip_spin = QDoubleSpinBox()
        self.clip_spin.setRange(0.5, 60.0)
        self.clip_spin.setValue(5.0)
        self.clip_spin.setSuffix(" s")
        self.load_btn = QPushButton("Load")
        self.load_btn.clicked.connect(self._load)
        self.status_label = QLabel("nothing loaded")

        # -- batch selector (shown only when the run dir has >1 batch) ---
        row3 = QHBoxLayout()
        self._batch_label = QLabel("Batch")
        row3.addWidget(self._batch_label)
        self.batch_combo = QComboBox()
        self.batch_combo.setToolTip(
            "Which classification batch's throws to review. Each batch keeps "
            "its own overrides."
        )
        self.batch_combo.currentIndexChanged.connect(self._on_batch_changed)
        row3.addWidget(self.batch_combo, 3)
        row3.addStretch(1)

        # -- timeline + legend -------------------------------------------
        self.timeline = ThrowTimeline()
        legend_html = (
            "timeline markers:  "
            "<span style='color:#2e9e4f'>━</span> "
            "throw (model, or overridden in)   "
            "<span style='color:#3b7dd8'>━</span> "
            "override to yes (model said no)   "
            "<span style='color:#8a8f98'>┊</span> "
            "model-yes excluded by override"
        )
        legend = QLabel(legend_html)
        legend.setTextFormat(Qt.TextFormat.RichText)

        # -- player + navigation ------------------------------------------
        self.player = VideoPlayerWidget(speeds=(1.0, 2.0, 4.0, 8.0))
        self.player.positionChanged.connect(self.timeline.set_position)
        self.timeline.seekRequested.connect(self.player.seek_ms)
        nav_row = QHBoxLayout()
        prev_btn = QPushButton("⏮ Previous throw")
        next_btn = QPushButton("Next throw ⏭")
        prev_btn.clicked.connect(self._prev_throw)
        next_btn.clicked.connect(self._next_throw)
        nav_row.addWidget(prev_btn)
        nav_row.addWidget(next_btn)
        nav_row.addStretch(1)

        # -- throw table ----------------------------------------------------
        tbl_row = QHBoxLayout()
        self.filter_combo = QComboBox()
        self.filter_combo.addItems(
            ["All clips", "Model: yes", "Effective throws", "Overridden"]
        )
        self.filter_combo.currentIndexChanged.connect(self._populate_table)
        tbl_row.addWidget(QLabel("Clips:"))
        tbl_row.addWidget(self.filter_combo)
        tbl_row.addStretch(1)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(
            ["Clip", "Start", "Model", "Conf", "Override verdict"]
        )
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Interactive
        )
        self.table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        self.table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self.table.itemClicked.connect(self._on_row_clicked)

        lay = QVBoxLayout(self)
        lay.addLayout(row1)
        lay.addLayout(row2)
        lay.addLayout(row3)
        # batch selector hidden until a multi-batch run dir loads
        self._set_batch_selector_visible(visible=False)
        self.stats_label = QLabel("")
        top_btns = QHBoxLayout()
        top_btns.addWidget(self.clip_spin)
        top_btns.addWidget(self.load_btn)
        top_btns.addStretch(1)
        top_btns.addWidget(self.stats_label)
        top_btns.addWidget(self.status_label)
        lay.addLayout(top_btns)
        lay.addWidget(self.timeline)
        lay.addWidget(legend)
        lay.addWidget(self.player, 2)
        lay.addLayout(nav_row)
        lay.addLayout(tbl_row)
        lay.addWidget(self.table, 1)

        # Transport shortcuts. WidgetWithChildrenShortcut keeps them scoped to
        # this tab (they never steal keys from the other tabs);
        # _shortcut_focus_ok keeps them out of text fields and spin boxes
        # within this tab.
        for seq, slot in [
            (
                QKeySequence(Qt.Key.Key_Left),
                lambda: self._seek_rel(-SEEK_STEP_MS),
            ),
            (
                QKeySequence(Qt.Key.Key_Right),
                lambda: self._seek_rel(SEEK_STEP_MS),
            ),
            (QKeySequence("N"), self._next_throw),
            (QKeySequence("P"), self._prev_throw),
        ]:
            sc = QShortcut(seq, self)
            sc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            sc.activated.connect(slot)

    # -- inputs -----------------------------------------------------------

    def _pick_video(self) -> None:
        """Open a file dialog for the original video (defaults to media/)."""
        start = vpc.picker_start_dir(
            self.video_edit.text(), for_file=True, fallback=vpc.MEDIA_DIR
        )
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select the original video",
            start,
            "Videos (*.mp4 *.m4v *.mkv *.mov *.avi *.webm);;All files (*)",
        )
        if path:
            self.video_edit.setText(path)

    def _pick_run_dir(self) -> None:
        """Open a directory dialog for the run dir (defaults to runs/)."""
        start = vpc.picker_start_dir(
            self.run_edit.text(), for_file=False, fallback=vpc.RUNS_DIR
        )
        d = QFileDialog.getExistingDirectory(self, "Select run dir", start)
        if d:
            self.run_edit.setText(d)
            self._prefill_from_run_info(Path(d))

    def _prefill_from_run_info(self, run_dir: Path) -> None:
        """Prefill video path and clip length from the run's run_info.json."""
        info = read_run_info(run_dir)
        if not info:
            return
        src = info.get("source_video")
        if src and Path(src).is_file() and not self.video_edit.text().strip():
            self.video_edit.setText(str(src))
        if isinstance(info.get("clip_length"), (int, float)):
            self.clip_spin.setValue(float(info["clip_length"]))

    def set_run_dir_text(self, path: str) -> None:
        """Prefill from a preprocessing result; loads automatically."""
        self.run_edit.setText(str(path))
        self._prefill_from_run_info(Path(path))
        self._load()

    # -- load ---------------------------------------------------------------

    def _load(self) -> None:
        """Load the video + run dir: build entries, markers and the table."""
        video = Path(self.video_edit.text().strip()).expanduser()
        run_dir = Path(self.run_edit.text().strip()).expanduser()
        if not video.is_file():
            QMessageBox.warning(self, "No video", f"Not a file:\n{video}")
            return
        if not run_dir.is_dir():
            QMessageBox.warning(
                self, "No run dir", f"Not a directory:\n{run_dir}"
            )
            return
        try:
            self._load_data(video, run_dir)
        except Exception as e:  # noqa: BLE001 — a failure must be visible
            self.status_label.setText(f"load failed: {e}")
            QMessageBox.critical(self, "Load failed", str(e))

    def _build_entries(
        self, run_dir: Path, results: dict[str, dict], clip_length: float
    ) -> list[dict]:
        """One entry per reviewable clip, in source-video time order.

        A batch over a frame-only set (results keyed by c_NNN) shows ONLY
        those clips — placed via the set manifest's source_frames — while
        the run dir's root-level original clips stay hidden (user-specified
        2026-11-21: don't mix cut_clips_final results with the unprocessed
        clips). Otherwise the original video clips are listed.
        """
        intervals = frame_set_intervals(run_dir)
        c_keys = [k for k in results if k in intervals]
        if c_keys:
            entries = []
            for key in c_keys:
                rec = results[key]
                start_ms, _set_name = intervals[key]
                entries.append(
                    {
                        "key": key,
                        "clip": run_dir,
                        "start_ms": start_ms,
                        "rec": rec,
                        "eff": effective_verdict(rec, self._overrides, key),
                        "overridden": key in self._overrides,
                    }
                )
            return sorted(entries, key=lambda e: e["start_ms"])

        clips = vpc.find_videos(run_dir)

        def sort_key(c: Path) -> tuple[bool, int, str]:
            idx = clip_index(c)
            return (idx is None, idx if idx is not None else 0, str(c))

        entries = []
        for i, c in enumerate(sorted(clips, key=sort_key)):
            key = clip_key(c)
            rec = results.get(key)
            idx = clip_index(c)
            pos = idx if idx is not None else i
            start_ms = int(pos * clip_length * 1000)
            entries.append(
                {
                    "key": key,
                    "clip": c,
                    "start_ms": start_ms,
                    "rec": rec,
                    "eff": effective_verdict(rec, self._overrides, key),
                    "overridden": key in self._overrides,
                }
            )
        return sorted(entries, key=lambda e: e["start_ms"])

    def _load_data(self, video: Path, run_dir: Path) -> None:
        """The actual load; called from _load so errors surface visibly."""
        self._setup_batches(run_dir)
        _source, results, self._overrides = self._batch_data(
            run_dir, self._batch_id
        )
        clip_length = self.clip_spin.value()

        entries = self._build_entries(run_dir, results, clip_length)
        if not entries:
            QMessageBox.warning(
                self, "No clips", f"No video files under:\n{run_dir}"
            )
            return
        self._entries = entries
        self._throws = [e for e in entries if e["eff"] is True]

        duration_ms = 0
        d = vpc.probe_duration(video)
        if d:
            duration_ms = int(d * 1000)
        else:
            last = entries[-1]["start_ms"] + int(clip_length * 1000)
            duration_ms = last

        self.player.load(video)
        self.timeline.set_range(duration_ms)
        self._rebuild_markers()
        self._populate_table()
        if not any(e["rec"] for e in entries):
            # obvious feedback: nothing to show until a batch has run
            self.status_label.setText(
                f"loaded {len(entries)} clips — no model results yet "
                "(run a batch in Analyze & Label first)"
            )
        else:
            self._set_status_line(entries)
        self._update_stats()

    # -- batch selection -------------------------------------------------

    def _set_batch_selector_visible(self, *, visible: bool) -> None:
        """Show/hide the batch selector row (its widgets, not a layout)."""
        self._batch_label.setVisible(visible)
        self.batch_combo.setVisible(visible)

    def _setup_batches(self, run_dir: Path) -> None:
        """Populate the batch selector and pick the active batch.

        The selector is shown only when the run dir has more than one batch;
        with zero or one batch it stays hidden and that batch (if any) is used
        directly. The most recently updated batch is the default selection, and
        a previously selected id is kept if it still exists.
        """
        batches = list_batches(run_dir)  # newest first
        self._batches = batches
        self._populating = True  # suppress _on_batch_changed while filling
        try:
            self.batch_combo.clear()
            for b in batches:
                self.batch_combo.addItem(b["id"], b["id"])
            if len(batches) > 1:
                self._set_batch_selector_visible(visible=True)
                idx = self.batch_combo.findData(self._batch_id)
                self.batch_combo.setCurrentIndex(max(idx, 0))
            elif len(batches) == 1:
                # single batch: use it directly, no selector needed
                self._set_batch_selector_visible(visible=False)
                self.batch_combo.setCurrentIndex(0)
            else:
                self._set_batch_selector_visible(visible=False)
                self.batch_combo.setCurrentIndex(-1)  # no batches at all
        finally:
            self._populating = False
        i = self.batch_combo.currentIndex()
        self._batch_id = batches[i]["id"] if (batches and i >= 0) else None

    def _batch_data(
        self, run_dir: Path, batch_id: str | None
    ) -> tuple[str | None, dict[str, dict], dict[str, dict]]:
        """(source name, {clip_key: record}, overrides) for a batch.

        With a batch id, that batch's own results and overrides are used (so
        you review/mark THAT batch's throws). Without one, the newest results
        source and the default overrides are used.
        """
        if batch_id is not None:
            state = load_batch(run_dir, batch_id)
            return (
                f"batch {batch_id}",
                dict(state.results),
                load_overrides(run_dir, batch_id),
            )
        source, results = latest_results_map(run_dir)
        return source, results, load_overrides(run_dir)

    def _on_batch_changed(self, _index: int) -> None:
        """Switch the active batch: swap its results + overrides in place.

        The video is NOT reloaded — only the model records and overrides are
        swapped, then entries/markers/table/status/stats are rebuilt. The
        entry SET may change too: a frame-set batch shows c_NNN clips (the
        root-level originals hidden), an original-clips batch shows those.
        """
        if self._populating or not self._entries:
            # programmatic fill (or nothing loaded yet) — _load handles it
            return
        run_dir = Path(self.run_edit.text().strip()).expanduser()
        i = self.batch_combo.currentIndex()
        self._batch_id = self.batch_combo.currentData() if i >= 0 else None
        _source, results, self._overrides = self._batch_data(
            run_dir, self._batch_id
        )
        self._entries = self._build_entries(
            run_dir, results, self.clip_spin.value()
        )
        self._throws = [e for e in self._entries if e["eff"] is True]
        self._rebuild_markers()
        self._populate_table()
        self._set_status_line(self._entries)
        self._update_stats()

    def _set_status_line(self, entries: list[dict]) -> None:
        """Set the 'N throws (...)' status line from the given entries."""
        n_model_yes = sum(1 for e in entries if self._model_yes(e["rec"]))
        n_ovr_in = sum(1 for e in self._throws if e["overridden"])
        n_excl = sum(
            1
            for e in entries
            if e["eff"] is False and self._model_yes(e["rec"])
        )
        n_throws = len(self._throws)
        self.status_label.setText(
            f"{n_throws} throws  ({n_model_yes} model-yes, "
            f"{n_ovr_in} overridden in, {n_excl} excluded by override)"
            f" | {len(entries)} clips"
        )

    def _rebuild_markers(self) -> None:
        """Rebuild the timeline markers from the current entries."""
        markers = []
        for e in self._entries:
            rec = e["rec"] or {}
            model_v = rec.get("is_curling_throw")
            conf = rec.get("confidence")
            base = f"{e['key']} · {fmt_time(e['start_ms'])}"
            if conf is not None:
                base += f" · conf {conf:.2f}"
            if e["eff"] is True and not e["overridden"]:
                tip = base + " · model YES"
                markers.append((e["start_ms"], MARKER_THROW, tip))
            elif e["eff"] is True:
                word = self._model_word(model_v)
                tip = f"{base} · override YES (model {word})"
                markers.append((e["start_ms"], MARKER_OVERRIDDEN_YES, tip))
            elif model_v is True and e["overridden"]:
                tip = f"{base} · model YES — overridden to NO"
                markers.append((e["start_ms"], MARKER_EXCLUDED, tip))
        self.timeline.set_markers(markers)

    @staticmethod
    def _model_word(v: object) -> str:
        """The model verdict as a word ('yes' / 'no' / '?')."""
        return "yes" if v is True else ("no" if v is False else "?")

    @staticmethod
    def _model_yes(rec: dict | None) -> bool:
        """True if the record's raw model verdict is yes."""
        return (rec or {}).get("is_curling_throw") is True

    # -- table ----------------------------------------------------------------

    def _passes_filter(self, e: dict) -> bool:
        """Whether an entry is visible under the current filter choice."""
        mode = self.filter_combo.currentIndex()
        model_v = (e["rec"] or {}).get("is_curling_throw")
        if mode == 1:
            return model_v is True
        if mode == 2:
            return e["eff"] is True
        if mode == 3:
            return e["overridden"]
        return True

    def _populate_table(self) -> None:
        """Rebuild the clip table rows (filtered) with override buttons."""
        rows = [e for e in self._entries if self._passes_filter(e)]
        self.table.setRowCount(len(rows))
        self._row_btns.clear()
        self._row_index.clear()
        for r, e in enumerate(rows):
            rec = e["rec"] or {}
            model_v = rec.get("is_curling_throw")
            conf = rec.get("confidence")
            self.table.setItem(r, 0, QTableWidgetItem(e["key"]))
            self.table.setItem(r, 1, QTableWidgetItem(fmt_time(e["start_ms"])))
            model_text = self._model_word(model_v) if rec else "—"
            self.table.setItem(r, 2, QTableWidgetItem(model_text))
            conf_text = f"{conf:.2f}" if conf is not None else ""
            self.table.setItem(r, 3, QTableWidgetItem(conf_text))
            btn = QPushButton()
            if e["overridden"]:
                ov = "YES" if self._overrides[e["key"]]["verdict"] else "NO"
                btn.setText(f"override {ov}")
            elif rec:
                btn.setText("model")
            else:
                btn.setText("—")
                btn.setEnabled(False)
            btn.setFixedWidth(130)
            # bind the key at creation time (the loop variable is shared)
            btn.clicked.connect(
                lambda _=False, key=e["key"]: self._cycle_override(key)
            )
            self.table.setCellWidget(r, 4, btn)
            cell = self.table.item(r, 0)
            if cell is not None:
                cell.setData(Qt.ItemDataRole.UserRole, e["key"])
            self._row_btns[e["key"]] = btn
            self._row_index[e["key"]] = r

    def _update_row(self, key: str) -> None:
        """Refresh one row's override button + filter visibility (O(1))."""
        btn = self._row_btns.get(key)
        if btn is None:
            return
        e = next((x for x in self._entries if x["key"] == key), None)
        if e is None:
            return
        if e["overridden"]:
            ov = "YES" if self._overrides[key]["verdict"] else "NO"
            btn.setText(f"override {ov}")
        elif e["rec"] is not None:
            btn.setText("model")
        idx = self._row_index.get(key)
        if idx is not None:
            hidden = not self._passes_filter(e)
            if self.table.isRowHidden(idx) != hidden:
                self.table.setRowHidden(idx, hidden)

    def _on_row_clicked(self, item: QTableWidgetItem) -> None:
        """Seek the player to the start of the clicked clip."""
        key = item.data(Qt.ItemDataRole.UserRole)
        for e in self._entries:
            if e["key"] == key:
                self.player.seek_ms(e["start_ms"])
                break

    # -- overrides ------------------------------------------------------------

    def _cycle_override(self, key: str) -> None:
        """Cycle: model verdict -> flipped -> other side -> back to model.

        The first click always flips the model's verdict (the common case).
        """
        e = next((x for x in self._entries if x["key"] == key), None)
        if e is None or e["rec"] is None:
            return
        model_v = bool(e["rec"]["is_curling_throw"])
        cur = self._overrides.get(key)
        if cur is None:
            new = not model_v
        elif cur["verdict"] != model_v:
            new = model_v  # redundant override -> the other side
        else:
            self._overrides.pop(key, None)
            new = None
        if new is not None:
            self._overrides[key] = {"verdict": new, "updated_at": now_iso()}
        # persist to the active batch's own overrides file (per-batch)
        save_overrides(
            Path(self.run_edit.text().strip()).expanduser(),
            self._overrides,
            self._batch_id,
        )

        e["overridden"] = key in self._overrides
        e["eff"] = effective_verdict(e["rec"], self._overrides, key)
        self._throws = [x for x in self._entries if x["eff"] is True]
        self._rebuild_markers()
        self._update_row(key)  # O(1): only this row's button + visibility
        # refresh the status line + metrics (precision changes with overrides)
        self._set_status_line(self._entries)
        self._update_stats()
        self.overrides_changed.emit()

    def _update_stats(self) -> None:
        """Recall (vs your labels) / precision, raw model verdicts.

        Precision = model-yes clips that carry a throw label over ALL
        model-yes clips (an unlabeled model-yes is a false positive).
        Only clips that HAVE a record count as classified; the rest stay
        'pending' in recall (same semantics as the browse pane).
        """
        run_dir = Path(self.run_edit.text().strip()).expanduser()
        labels = load_labels(run_dir) if run_dir.is_dir() else {}
        verdicts = {
            e["key"]: e["rec"]["is_curling_throw"]
            for e in self._entries
            if e["rec"]
        }
        m = compute_metrics(verdicts, labels)
        self.stats_label.setText(format_metrics(m))

    def refresh_stats(self) -> None:
        """Re-read labels from disk (they may have changed elsewhere)."""
        if self._entries:
            self._update_stats()

    # -- navigation ----------------------------------------------------

    def _shortcut_focus_ok(self) -> bool:
        """Whether transport shortcuts may fire for the focused widget.

        They must not hijack keys meant for text fields or spin boxes
        (arrows move the cursor, letters get typed).
        """
        w = QApplication.focusWidget()
        return not isinstance(w, (QLineEdit, QComboBox, QAbstractSpinBox))

    def _seek_rel(self, delta_ms: int) -> None:
        """Seek relative to the current position (←/→ keys)."""
        if not self._shortcut_focus_ok():
            return
        self.player.seek_ms(self.player.position_ms() + delta_ms)

    def _next_throw(self) -> None:
        """Jump to the next throw after the current position."""
        if not self._shortcut_focus_ok():
            return
        pos = self.player.position_ms()
        cands = [t for t in self._throws if t["start_ms"] > pos + 1000]
        if not cands:
            self.status_label.setText("no more throws after this point")
            return
        self._goto_throw(cands[0]["start_ms"])

    def _prev_throw(self) -> None:
        """Jump to the previous throw before the current position."""
        if not self._shortcut_focus_ok():
            return
        pos = self.player.position_ms()
        cands = [t for t in self._throws if t["start_ms"] < pos - 1500]
        if not cands:
            self.status_label.setText("no earlier throws")
            return
        self._goto_throw(cands[-1]["start_ms"])

    def _goto_throw(self, start_ms: int) -> None:
        """Seek to a throw, preserving the current play/pause state.

        A playing video keeps playing instead of being toggled off.
        """
        playing = self.player.is_playing()
        self.player.seek_ms(start_ms)
        self.player.set_playing(playing=playing)
