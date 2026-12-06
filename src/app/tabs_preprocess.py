"""Preprocess tab: one button runs the whole pipeline for a new video.

Split into clips + extract frames, then the CLI cut pipeline (stone_motion
-> cut_stone_probe -> cut_conf_test -> cut_clips) and contact sheets, all in
background workers (app/batch.py). When everything is done, emits
run_ready(run_dir, clip_source) so the other tabs prefill with
cut_clips_final already selected.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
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
from app.batch import CutClipsWorker, PreprocessWorker


VIDEO_FILTER = "Videos (*.mp4 *.m4v *.mkv *.mov *.avi *.webm);;All files (*)"


def _fmt_elapsed(seconds: float) -> str:
    """Format a duration as 'Xm YYs' (plain seconds under a minute)."""
    m, s = divmod(int(seconds), 60)
    return f"{m}m {s:02d}s" if m else f"{s}s"


class PreprocessTab(QWidget):
    """One click: split + frames + cut_clips_final + sheets for a video.

    The decode backend is chosen automatically (pyav for AV1, which OpenCV
    cannot decode; opencv otherwise). Emits run_ready(run_dir, source) when
    the whole pipeline is done.
    """

    run_ready = Signal(str, str)  # run_dir, clip set to prefill in analyze

    def __init__(self, parent: QWidget | None = None) -> None:
        """Build the form; no video is loaded until one is picked."""
        super().__init__(parent)
        self._worker: PreprocessWorker | None = None
        self._cut_worker: CutClipsWorker | None = None
        self._video_path: Path | None = None
        self._t0: float | None = None
        self._cut_stage_label = ""
        self._cut_detail = ""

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
        self.clip_spin.setValue(10.0)
        self.clip_spin.setSuffix(" s")
        form.addRow("Clip length", self.clip_spin)

        self.fps_spin = QDoubleSpinBox()
        self.fps_spin.setRange(0.1, 30.0)
        self.fps_spin.setSingleStep(0.5)
        self.fps_spin.setValue(1.0)
        self.fps_spin.setSuffix(" fps")
        form.addRow("Frame rate", self.fps_spin)

        self.jpeg_spin = QSpinBox()
        self.jpeg_spin.setRange(2, 31)
        self.jpeg_spin.setValue(4)
        form.addRow("JPEG quality (2 best .. 31 smallest)", self.jpeg_spin)

        self.device_combo = QComboBox()
        self.device_combo.addItems(["auto", "cpu", "cuda"])
        self.device_combo.setToolTip(
            "YOLO inference device for stone_motion + cut_conf_test; "
            "auto = cuda if available"
        )
        form.addRow("YOLO device", self.device_combo)

        self.outdir_edit = QLineEdit(str(vpc.RUNS_DIR))
        outdir_row = QHBoxLayout()
        outdir_row.addWidget(self.outdir_edit, 1)
        pick_out = QPushButton("Browse...")
        pick_out.clicked.connect(self._pick_outdir)
        outdir_row.addWidget(pick_out)
        form.addRow("Output root", outdir_row)

        self.start_btn = QPushButton("Run Full Preprocessing")
        self.start_btn.setToolTip(
            "split into clips + extract frames, then build cut_clips_final "
            "(YOLO boxes, scene cuts, stone gate) and contact sheets"
        )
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
        """Validate the inputs and start split + extract, then cut pipeline."""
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

        self._t0 = time.monotonic()
        self._video_path = video
        self._worker = PreprocessWorker(
            video,
            self.clip_spin.value(),
            self.fps_spin.value(),
            self.jpeg_spin.value(),
            outdir,
        )
        self._worker.log.connect(self._log)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_ok.connect(self._on_split_done)
        self._worker.failed.connect(self._on_failed)
        self.start_btn.setEnabled(False)
        self.progress.setValue(0)
        self._worker.start()

    def _on_progress(self, i: int, n: int, label: str) -> None:
        """Update the progress bar (splitting / extracting phase)."""
        self.progress.setMaximum(max(1, n))
        self.progress.setValue(i)
        self.progress.setFormat(f"{label} {i}/{n}")

    def _on_split_done(
        self, run_dir: str, n_clips: int, errors: list[str]
    ) -> None:
        """Log the split outcome, then start the cut pipeline on it."""
        self._log(f"\n{n_clips} clips written to {run_dir}")
        if errors:
            self._log(
                f"{len(errors)} frame extractions FAILED "
                "(clips keep their old frames):"
            )
            for e in errors[:10]:
                self._log(f"  {e}")
        else:
            self._log("all clips have frames.")
        video = self._video_path
        if video is None:
            return
        self._start_cuts(Path(run_dir), video)

    # -- cut pipeline (auto-started after split) ------------------------------

    def _start_cuts(self, run_dir: Path, video: Path) -> None:
        """Start the four-stage CLI cut pipeline + sheets on a run dir."""
        # OpenCV cannot decode AV1; everything else it handles fine. ffprobe
        # reports the codec_name as "av1" (the "av01" fourcc is only what
        # ffmpeg's decoder line prints), so match both.
        codec = vpc.probe_codec(video)
        if codec in ("av1", "av01") or (
            codec is None and video.suffix.lower() == ".webm"
        ):
            backend = "pyav"
        else:
            backend = "opencv"
        self._log(f"decode backend: {backend} (codec: {codec or 'unknown'})")

        self._cut_worker = CutClipsWorker(
            run_dir, video, backend, self.device_combo.currentText()
        )
        self._cut_worker.log.connect(self._log)
        self._cut_worker.stage.connect(self._on_cut_stage)
        self._cut_worker.progress.connect(self._on_cut_progress)
        self._cut_worker.detail.connect(self._on_cut_detail)
        self._cut_worker.finished_ok.connect(self._on_cuts_done)
        self._cut_worker.failed.connect(self._on_failed)
        self._cut_worker.start()

    def _on_cut_stage(self, i: int, n: int) -> None:
        """Reset the progress bar for a new cut-pipeline stage."""
        self._cut_stage_label = f"cut stage {i}/{n}"
        self._cut_detail = ""
        self.progress.setMaximum(1)
        self.progress.setValue(0)
        self.progress.setFormat(f"{self._cut_stage_label} ...")

    def _on_cut_progress(self, i: int, n: int) -> None:
        """Fill the progress bar within the current cut-pipeline stage."""
        self.progress.setMaximum(max(1, n))
        self.progress.setValue(i)
        fmt = f"{self._cut_stage_label} {i}/{n}"
        if self._cut_detail:
            fmt += f" · {self._cut_detail}"
        self.progress.setFormat(fmt)

    def _on_cut_detail(self, text: str) -> None:
        """Show a stage detail (e.g. cuts detected) in the progress bar."""
        self._cut_detail = text
        self.progress.setFormat(f"{self._cut_stage_label} · {text}")

    def _on_cuts_done(self, run_dir: str) -> None:
        """Log the total time and hand the run dir to the other tabs."""
        self.start_btn.setEnabled(True)
        self.progress.setValue(self.progress.maximum())
        self.progress.setFormat("%p%")
        t0 = self._t0
        if t0 is not None:
            self._log(
                f"\ncut_clips_final/ + sheets ready in {run_dir} "
                f"(total time: {_fmt_elapsed(time.monotonic() - t0)})"
            )
        else:
            self._log(f"\ncut_clips_final/ + sheets ready in {run_dir}")
        self.run_ready.emit(run_dir, "cut_clips_final")

    def _on_failed(self, msg: str) -> None:
        """Log the failure and show a critical message box."""
        self.start_btn.setEnabled(True)
        self.progress.setFormat("%p%")
        self._log(f"FAILED: {msg}")
        QMessageBox.critical(self, "Preprocessing failed", msg)
