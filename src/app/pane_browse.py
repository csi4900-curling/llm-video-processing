"""Split-view clip/frame browser with throw labeling (used in the Analyze tab).

Left:  clip list with model verdict (after overrides) and your label. The
       clips are either the run dir's original video clips or one of the
       frame-only sets (condensed/, cut_clips_final/, cut_clips_merged_beta/),
       selected via set_run_dir(path, clip_source).
Right: video player / enlarged frame, filmstrip of the clip's frames, and a
       details panel (model reason/description). Frame-only clips have no
       video — only the filmstrip and details apply to them.

Your labels are personal reference only and default to no-throw; they are
stored in <run dir>/labels.json (throws only). Overriding the *model's*
verdict happens in the Watch tab (<run dir>/overrides.json) and is shown here.
"""

from __future__ import annotations

import html
import time
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QPixmap, QResizeEvent, QShortcut
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QTextBrowser,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

import vp_common as vpc
from app.batch import (
    ResultsLoader,
    clip_key,
    compute_metrics,
    effective_verdict,
    format_metrics,
    load_labels,
    load_overrides,
    save_labels,
)
from app.widgets import FrameStrip, VideoPlayerWidget


class BrowsePane(QWidget):
    """Clip/frame split view + labeling. Load a run dir with set_run_dir().

    Performance notes: clip rows are created once per run dir and afterwards
    only updated in place (no full rebuilds on progress/label clicks), and the
    results JSON is parsed off the GUI thread by ResultsLoader.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        """Build the split view; no run dir is loaded until set_run_dir()."""
        super().__init__(parent)
        self._run_dir: Path | None = None
        self._batch_id: str | None = None  # which batch's overrides to apply
        self._clips: list[Path] = []
        self._labels: dict[str, bool] = {}
        self._overrides: dict[str, dict] = {}
        self._results: dict[str, dict] = {}
        self._source: str | None = None
        # clip_key -> row
        self._items: dict[str, QTreeWidgetItem] = {}
        # clip_key -> last model text
        self._model_cache: dict[str, str] = {}
        self._loader: ResultsLoader | None = None
        # invalidates stale loader results
        self._load_gen = 0
        self._pending_force = False

        # -- toolbar ---------------------------------------------------
        bar = QHBoxLayout()
        bar.addWidget(QLabel("Filter:"))
        self.filter_combo = QComboBox()
        self.filter_combo.addItems(
            [
                "All clips",
                "My labels: throw",
                "Model: yes (effective)",
                "Disagreements (me vs model)",
            ]
        )
        bar.addWidget(self.filter_combo)
        bar.addStretch(1)
        self.stats_label = QLabel("")
        self.mark_btn = QPushButton("Mark throw  [T]")
        self.unmark_btn = QPushButton("Unmark")
        self.label_hint = QLabel("")
        bar.addWidget(self.stats_label)
        bar.addWidget(self.mark_btn)
        bar.addWidget(self.unmark_btn)
        bar.addWidget(self.label_hint)

        # -- left: clip list ---------------------------------------------
        self.clip_list = QTreeWidget()
        self.clip_list.setHeaderLabels(
            ["Clip", "Model (effective)", "My label"]
        )
        self.clip_list.setRootIsDecorated(False)
        self.clip_list.setColumnWidth(0, 110)
        self.clip_list.itemSelectionChanged.connect(self._on_selection)

        # -- right: preview stack / frames / details --------------------
        self.player = VideoPlayerWidget(speeds=(1.0,))
        self.frame_view = _FrameView()
        back_btn = QPushButton("◀ Back to video")
        back_row = QHBoxLayout()
        back_row.addWidget(back_btn)
        back_row.addStretch(1)
        frame_page = QWidget()
        fp = QVBoxLayout(frame_page)
        fp.setContentsMargins(0, 0, 0, 0)
        fp.addLayout(back_row)
        fp.addWidget(self.frame_view, 1)
        back_btn.clicked.connect(lambda: self._stack.setCurrentIndex(0))

        self._stack = QStackedWidget()
        self._stack.addWidget(self.player)  # page 0: video
        self._stack.addWidget(frame_page)  # page 1: enlarged frame

        self.frames_strip = FrameStrip()
        self.frames_strip.frameClicked.connect(self._show_frame)

        self.details = QTextBrowser()
        self.details.setOpenExternalLinks(False)
        self.details.setMaximumHeight(150)

        right = QSplitter(Qt.Orientation.Vertical)
        right.addWidget(self._stack)
        right.addWidget(self.frames_strip)
        right.addWidget(self.details)
        right.setSizes([420, 130, 150])

        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(self.clip_list)
        split.addWidget(right)
        split.setSizes([380, 900])

        lay = QVBoxLayout(self)
        lay.addLayout(bar)
        lay.addWidget(split, 1)

        self.mark_btn.clicked.connect(lambda: self._set_label(on=True))
        self.unmark_btn.clicked.connect(lambda: self._set_label(on=False))
        self.filter_combo.currentIndexChanged.connect(self._apply_filter)

        # Shortcuts only fire while this pane (or a child) has focus, so they
        # never steal keys from line edits on the other tabs.
        for seq, slot in [
            (QKeySequence("T"), lambda: self._set_label(on=None)),  # toggle
            (QKeySequence(Qt.Key.Key_Space), self.player.toggle_playback),
            (QKeySequence(Qt.Key.Key_Up), lambda: self._step(-1)),
            (QKeySequence(Qt.Key.Key_Down), lambda: self._step(1)),
        ]:
            sc = QShortcut(seq, self)
            sc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            sc.activated.connect(slot)

    # -- loading -------------------------------------------------------

    def set_run_dir(self, path: Path | None, clip_source: str = "") -> None:
        """Load a run dir: rebuild the clip list and start a results load.

        ``clip_source`` picks which clips to show: "" (default) = video files
        anywhere under the run dir; otherwise the subdirs of
        <run>/<clip_source>/ that contain frame_*.jpg.
        """
        self._load_gen += 1  # invalidate any in-flight loader result
        self._run_dir = (
            Path(path) if path is not None and Path(path).is_dir() else None
        )
        self._batch_id = None  # batches differ per run dir; reset the pick
        self.clip_list.clear()
        self._items.clear()
        self._model_cache.clear()
        self._results = {}
        self._source = None
        if self._run_dir is None:
            self._clips = []
            self.label_hint.setText("")
            return
        self._clips = self._discover_clips(clip_source)
        self._labels = load_labels(self._run_dir)
        self._overrides = load_overrides(self._run_dir, self._batch_id)
        for clip in self._clips:
            key = clip_key(clip)
            item = QTreeWidgetItem(
                [key, "—", "throw" if self._labels.get(key) else ""]
            )
            item.setData(0, Qt.ItemDataRole.UserRole, str(clip))
            if key in self._labels:
                f = item.font(2)
                f.setBold(True)
                item.setFont(2, f)
            item.setHidden(not self._passes_filter(key))
            self.clip_list.addTopLevelItem(item)
            self._items[key] = item
        self._update_hint()
        self._update_stats()
        self._start_loader(force=True)

    def _discover_clips(self, clip_source: str) -> list[Path]:
        """The pane's clips for the selected source (mirrors AnalyzeTab)."""
        run_dir = self._run_dir
        if run_dir is None:
            return []
        if not clip_source:
            return vpc.find_videos(run_dir)
        set_dir = run_dir / clip_source
        if not set_dir.is_dir():
            return []
        return sorted(
            d for d in set_dir.iterdir() if d.is_dir() and vpc.find_frames(d)
        )

    def set_batch_id(self, batch_id: str | None) -> None:
        """Show a specific batch's model answers + overrides in the pane.

        Called when a batch row is selected in the Analyze tab: both the
        model-verdict column and the override marks follow the pick, so
        several batches can be reviewed one after another. ``None`` means
        "no specific batch" (falls back to the newest results source and
        run-level overrides).
        """
        if self._batch_id == batch_id:
            return
        self._batch_id = batch_id
        if self._run_dir is None or not self._run_dir.is_dir():
            return
        self._overrides = load_overrides(self._run_dir, self._batch_id)
        self._apply_updates()
        self._start_loader(force=True)

    def refresh_results(self, *, force: bool = False) -> None:
        """Re-read model results + overrides (call as batches progress/finish).

        Throttled to ~1.5 s between re-reads; pass force=True for batch
        finish. Overrides are tiny and read synchronously (applied
        immediately); the big results JSON is parsed off-thread by
        ResultsLoader.
        """
        now = time.monotonic()
        if not force and now - getattr(self, "_last_refresh", 0.0) < 1.5:
            return
        self._last_refresh = now
        if self._run_dir is None or not self._run_dir.is_dir():
            return
        self._overrides = load_overrides(self._run_dir, self._batch_id)
        self._apply_updates()  # reflects override changes right away
        self._start_loader(force=force)

    def _start_loader(self, *, force: bool = False) -> None:
        """Start a ResultsLoader for the current run dir (if not running)."""
        if self._run_dir is None:
            return
        if self._loader is not None and self._loader.isRunning():
            if force:
                # re-load once the in-flight one ends
                self._pending_force = True
            return
        gen = self._load_gen

        def on_loaded(source: str | None, rmap: dict) -> None:
            if gen != self._load_gen or self._run_dir is None:
                pass  # stale result (run dir changed) — drop it
            else:
                self._source = source or None
                self._results = rmap or {}
                self._apply_updates()
            if self._pending_force and not (
                self._loader is not None and self._loader.isRunning()
            ):
                self._pending_force = False
                self._start_loader(force=True)

        loader = ResultsLoader(self._run_dir, self._batch_id)
        loader.loaded.connect(on_loaded)
        self._loader = loader
        loader.start()

    def wait_loader(self, timeout_ms: int = 5000) -> None:
        """Wait for an in-flight results load to finish (exit / tests)."""
        if self._loader is not None and self._loader.isRunning():
            self._loader.wait(timeout_ms)

    # -- population (incremental) ----------------------------------------

    def _model_text(self, key: str) -> str:
        """The model-verdict cell text for a clip (with override marker)."""
        rec = self._results.get(key)
        if rec is None:
            return "—"
        v = rec.get("is_curling_throw")
        conf = rec.get("confidence")
        base = ("?" if v is None else ("YES" if v else "no")) + (
            f" {conf:.2f}" if isinstance(conf, (int, float)) else ""
        )
        if key in self._overrides:
            ov = "YES" if self._overrides[key]["verdict"] else "NO"
            base += f"  ⚠→{ov}"
        return base

    def _passes_filter(self, key: str) -> bool:
        """Whether a clip is visible under the current filter combo choice."""
        mode = self.filter_combo.currentIndex()
        labeled = bool(self._labels.get(key))
        eff = effective_verdict(self._results.get(key), self._overrides, key)
        if mode == 1:
            return labeled
        if mode == 2:
            return eff is True
        if mode == 3:
            return eff is not None and bool(eff) != labeled
        return True

    def _apply_updates(self) -> None:
        """Update model text + filter visibility in place; no item churn."""
        for clip in self._clips:
            key = clip_key(clip)
            item = self._items[key]
            text = self._model_text(key)
            if text != self._model_cache.get(key):
                item.setText(1, text)
                self._model_cache[key] = text
            hidden = not self._passes_filter(key)
            if item.isHidden() != hidden:
                item.setHidden(hidden)
        self._update_stats()

    def _apply_filter(self) -> None:
        """Re-apply the filter combo's visibility rule to every row."""
        for clip in self._clips:
            key = clip_key(clip)
            item = self._items[key]
            hidden = not self._passes_filter(key)
            if item.isHidden() != hidden:
                item.setHidden(hidden)

    def _update_hint(self) -> None:
        """Update the 'N marked as throw' hint label."""
        n_throws = sum(1 for c in self._clips if self._labels.get(clip_key(c)))
        self.label_hint.setText(
            f"{n_throws} marked as throw (default: no-throw)"
        )

    def _update_stats(self) -> None:
        """recall/precision from raw model verdicts and your labels."""
        verdicts = {
            k: (r or {}).get("is_curling_throw")
            for k, r in self._results.items()
        }
        m = compute_metrics(verdicts, self._labels)
        text = format_metrics(m)
        if self._source:
            # which results the verdict column / metrics come from
            text += f"   · {self._source}"
        self.stats_label.setText(text)

    # -- selection / preview ---------------------------------------------

    def _current_clip(self) -> Path | None:
        """The clip of the selected row, or None if nothing is selected."""
        item = self.clip_list.currentItem()
        return Path(item.data(0, Qt.ItemDataRole.UserRole)) if item else None

    @staticmethod
    def _preview_video(clip_dir: Path) -> Path | None:
        """The set's GUI preview cut for a frame-only clip, if built."""
        p = clip_dir.parent / ".preview" / f"{clip_dir.name}.mp4"
        return p if p.is_file() else None

    def _on_selection(self) -> None:
        """Load the selected clip into the player, filmstrip and details."""
        clip = self._current_clip()
        if clip is None:
            return
        self._stack.setCurrentIndex(0)
        if clip.is_file():
            self.player.load(clip)
        else:
            # frame-only sets pass the clip dir itself as the "clip"; play
            # its preview cut (built from the scenedetect interval) if one
            # exists — GUI playback only, never model input
            preview = self._preview_video(clip)
            if preview is not None:
                self.player.load(preview)
        frames = vpc.find_frames(clip if clip.is_dir() else clip.parent)
        self.frames_strip.set_frames(frames)
        self._show_details(clip)

    def _show_frame(self, i: int) -> None:
        """Enlarge frame i (from the filmstrip) in the preview stack."""
        f = self.frames_strip.frame_at(i)
        if f is None:
            return
        pm = QPixmap(str(f))
        if not pm.isNull():
            self.frame_view.set_pixmap(pm)
        self._stack.setCurrentIndex(1)

    def _show_details(self, clip: Path) -> None:
        """Render the details panel (label, model verdict, reason, ...)."""
        key = clip_key(clip)
        rec = self._results.get(key)
        parts = [f"<b>{html.escape(key)}</b>"]
        if clip.is_dir():
            has_preview = self._preview_video(clip) is not None
            parts.append(
                "frame-only clip — preview cut playing above (the model "
                "sees the frames, not this video)"
                if has_preview
                else "frame-only clip (no preview cut — use the filmstrip)"
            )
        label_text = "THROW" if self._labels.get(key) else "no-throw (default)"
        parts.append(f"my label: <b>{label_text}</b>")
        if rec is None:
            parts.append("model: not classified yet")
        else:
            v = rec.get("is_curling_throw")
            conf = rec.get("confidence")
            verdict = "?" if v is None else ("YES" if v else "no")
            line = f"model ({html.escape(self._source or '?')}): {verdict}" + (
                f" conf={conf:.2f}" if isinstance(conf, (int, float)) else ""
            )
            if key in self._overrides:
                ov = "YES" if self._overrides[key]["verdict"] else "NO"
                line += f" — <b>overridden to {ov}</b>"
            parts.append(line)
            for field in ("reason", "description", "error"):
                val = rec.get(field)
                if val:
                    parts.append(f"{field}: {html.escape(str(val))}")
        self.details.setHtml("<br>".join(parts))

    # -- labeling -------------------------------------------------------

    def _set_label(self, *, on: bool | None) -> None:
        """Set the current clip's label; on=None toggles.

        True marks throw, False unmarks. Updates only the affected row (O(1) —
        no list rebuild).
        """
        clip = self._current_clip()
        if clip is None or self._run_dir is None:
            return
        key = clip_key(clip)
        cur = bool(self._labels.get(key))
        new = (not cur) if on is None else bool(on)
        if new:
            self._labels[key] = True
        else:
            self._labels.pop(key, None)
        save_labels(self._run_dir, self._labels)
        item = self._items.get(key)
        if item is not None:
            item.setText(2, "throw" if new else "")
            f = item.font(2)
            f.setBold(new)
            item.setFont(2, f)
            hidden = not self._passes_filter(key)
            if item.isHidden() != hidden:
                item.setHidden(hidden)
        self._update_hint()
        self._update_stats()
        self._show_details(clip)

    def _step(self, delta: int) -> None:
        """Move the selection to the next/previous visible clip (wrapping)."""
        visible = []
        for r in range(self.clip_list.topLevelItemCount()):
            item = self.clip_list.topLevelItem(r)
            if item is not None and not item.isHidden():
                visible.append(item)
        if not visible:
            return
        cur = self.clip_list.currentItem()
        if cur is None or cur not in visible:
            target = visible[0] if delta > 0 else visible[-1]
        else:
            idx = visible.index(cur)
            target = visible[(idx + delta) % len(visible)]
        self.clip_list.setCurrentItem(target)


class _FrameView(QLabel):
    """Full-size frame display (scaled to fit, aspect preserved)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        """Build an empty frame view with a dark background."""
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet("background: #1e2126;")
        self._pm: QPixmap | None = None

    def set_pixmap(self, pm: QPixmap) -> None:
        """Show a frame immediately (and keep it across resizes)."""
        # Push to the QLabel NOW — this class has no paintEvent of its own, so
        # update() alone would keep showing whatever a resize last pushed.
        self._pm = pm
        self._repaint()

    def resizeEvent(self, ev: QResizeEvent) -> None:
        """Re-scale the current frame to the new size."""
        super().resizeEvent(ev)
        self._repaint()

    def _repaint(self) -> None:
        if self._pm is not None and not self._pm.isNull():
            self.setPixmap(
                self._pm.scaled(
                    self.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
