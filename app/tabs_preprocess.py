"""Preprocess tab: pick a video, one click splits it and extracts frames."""

from __future__ import annotations

import math
from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

import vp_common as vpc
from app.batch import PreprocessWorker


VIDEO_FILTER = "Videos (*.mp4 *.m4v *.mkv *.mov *.avi *.webm);;All files (*)"


class PreprocessTab(QWidget):
    """Split a video into 5 s clips and extract uniform-fps JPEG frames.

    Clips are re-encoded without audio; emits run_ready(run_dir) when
    finished.
    """

    run_ready = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        """Build the form; no video is loaded until one is picked."""
        super().__init__(parent)
        self._worker: PreprocessWorker | None = None

        form = QFormLayout()
        self.video_edit = QLineEdit()
        self.video_edit.setPlaceholderText(
            "path to a video file (e.g. a full match)"
        )
        video_row = QHBoxLayout()
        video_row.addWidget(self.video_edit, 1)
        pick_video = QPushButton("Browse...")
        pick_video.clicked.connect(self._pick_video)
        video_row.addWidget(pick_video)
        form.addRow("Video", video_row)
        self.duration_label = QLabel("")

        self.clip_spin = QDoubleSpinBox()
        self.clip_spin.setRange(1.0, 60.0)
        self.clip_spin.setSingleStep(0.5)
        self.clip_spin.setValue(5.0)
        self.clip_spin.setSuffix(" s")
        form.addRow("Clip length", self.clip_spin)

        self.fps_spin = QDoubleSpinBox()
        self.fps_spin.setRange(0.1, 30.0)
        self.fps_spin.setSingleStep(0.5)
        self.fps_spin.setValue(4.0)
        self.fps_spin.setSuffix(" fps")
        form.addRow("Frame rate", self.fps_spin)

        self.jpeg_spin = QSpinBox()
        self.jpeg_spin.setRange(2, 31)
        self.jpeg_spin.setValue(4)
        form.addRow("JPEG quality (2 best .. 31 smallest)", self.jpeg_spin)

        self.outdir_edit = QLineEdit(str(vpc.RUNS_DIR))
        outdir_row = QHBoxLayout()
        outdir_row.addWidget(self.outdir_edit, 1)
        pick_out = QPushButton("Browse...")
        pick_out.clicked.connect(self._pick_outdir)
        outdir_row.addWidget(pick_out)
        form.addRow("Output root", outdir_row)

        self.start_btn = QPushButton("Split + Extract Frames")
        self.start_btn.clicked.connect(self._start)
        self.progress = QProgressBar()
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)

        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(self.duration_label)
        lay.addWidget(self.start_btn)
        lay.addWidget(self.progress)
        lay.addWidget(self.log_view, 1)

    # -- helpers ------------------------------------------------------------

    def _log(self, msg: str) -> None:
        """Append a line to the log view."""
        self.log_view.appendPlainText(msg)

    def _pick_video(self) -> None:
        """Open a file dialog (defaults to media/) and probe the video."""
        start = vpc.picker_start_dir(
            self.video_edit.text(), for_file=True, fallback=vpc.MEDIA_DIR
        )
        path, _ = QFileDialog.getOpenFileName(
            self, "Select video", start, VIDEO_FILTER
        )
        if path:
            self.video_edit.setText(path)
            self._probe()

    def _pick_outdir(self) -> None:
        """Open a directory dialog for the output root (defaults to runs/)."""
        start = vpc.picker_start_dir(
            self.outdir_edit.text(), for_file=False, fallback=vpc.RUNS_DIR
        )
        d = QFileDialog.getExistingDirectory(self, "Select output root", start)
        if d:
            self.outdir_edit.setText(d)

    def _probe(self) -> None:
        """Show the video's duration and estimated clip count (if readable)."""
        p = Path(self.video_edit.text().strip())
        if not p.is_file():
            self.duration_label.setText("")
            return
        d = vpc.probe_duration(p)
        if not d:
            self.duration_label.setText("could not read duration")
            return
        n = math.ceil(d / self.clip_spin.value() - 1e-6)
        self.duration_label.setText(
            f"duration: {d:.1f}s → ~{n} clips at {self.clip_spin.value():g}s"
        )

    # -- run ------------------------------------------------------------------

    def _start(self) -> None:
        """Validate the inputs and start the preprocessing worker."""
        video = Path(self.video_edit.text().strip()).expanduser()
        outdir = Path(self.outdir_edit.text().strip()).expanduser()
        if not video.is_file():
            QMessageBox.warning(self, "No video", f"Not a file:\n{video}")
            return
        if not outdir.is_dir():
            QMessageBox.warning(
                self, "No output dir", f"Not a directory:\n{outdir}"
            )
            return

        self._worker = PreprocessWorker(
            video,
            self.clip_spin.value(),
            self.fps_spin.value(),
            self.jpeg_spin.value(),
            outdir,
        )
        self._worker.log.connect(self._log)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_ok.connect(self._on_done)
        self._worker.failed.connect(self._on_failed)
        self.start_btn.setEnabled(False)
        self.progress.setValue(0)
        self._worker.start()

    def _on_progress(self, i: int, n: int) -> None:
        """Update the progress bar while clips are split."""
        self.progress.setMaximum(max(1, n))
        self.progress.setValue(i)
        self.progress.setFormat(f"splitting clip {i}/{n}")

    def _on_done(self, run_dir: str, n_clips: int, errors: list[str]) -> None:
        """Log the outcome and emit run_ready with the new run dir."""
        self.start_btn.setEnabled(True)
        self.progress.setFormat("%p%")
        self._log(f"\n{n_clips} clips written to {run_dir}")
        if errors:
            self._log(
                f"{len(errors)} frame extractions FAILED "
                "(clips keep their old frames):"
            )
            for e in errors[:10]:
                self._log(f"  {e}")
        else:
            self._log("all clips have frames — ready to analyze.")
        self.run_ready.emit(run_dir)

    def _on_failed(self, msg: str) -> None:
        """Log the failure and show a critical message box."""
        self.start_btn.setEnabled(True)
        self.progress.setFormat("%p%")
        self._log(f"FAILED: {msg}")
        QMessageBox.critical(self, "Preprocessing failed", msg)
