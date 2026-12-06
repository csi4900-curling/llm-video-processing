#!/usr/bin/env python3
"""PySide6 GUI for the video processing pipeline.

Tabs:
  Preprocess — pick a video, one click: split + frames + cut_clips_final
               (YOLO boxes, scene cuts, stone gate) + contact sheets.
  Analyze    — classify clips via the local OpenAI-compatible endpoint; batches
               pause/resume across sessions (state in <run dir>/gui_batches/).
               The bottom half is the split-view clip/frame browser with your
               throw labels (<run dir>/labels.json, default no-throw).
  Watch      — review the original video: all model-detected throws marked on a
               timeline, jump to next/previous throw, override the model's
               verdict per clip (<run dir>/overrides.json).

Run from the project root:
    python src/app/main.py    (or: python -m src.app.main)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING


# Make the project root importable no matter how this file is launched.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import vp_common as vpc  # noqa: E402


def _pin_cuda_gpu(env_file: Path) -> None:
    """Pin this process to a chosen GPU *before* any CUDA context is created.

    The FFmpeg multimedia backend may hardware-decode video on the GPU (NVDEC).
    If the inference server already fills GPU 0, decoding there intermittently
    OOMs ("cuMemAlloc ... CUDA_ERROR_OUT_OF_MEMORY") while seeking/forwarding.
    Setting CUDA_VISIBLE_DEVICES to a spare GPU (e.g. "1") makes all in-process
    CUDA use — video decode included — target that GPU instead.

    A shell export of CUDA_VISIBLE_DEVICES always wins; otherwise the value is
    read from the project .env. The unsloth server is a separate process and is
    unaffected by this.
    """
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        return  # already controlled from the shell
    value = vpc.load_env_file(env_file).get("CUDA_VISIBLE_DEVICES", "").strip()
    if value:
        os.environ["CUDA_VISIBLE_DEVICES"] = value
        print(
            f"[gpu] CUDA_VISIBLE_DEVICES={value} (from .env) — "
            f"video decode pinned to this GPU"
        )


# Must run before Qt/FFmpeg can create a CUDA context, hence at import time.
_pin_cuda_gpu(vpc.ENV_FILE)

from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QMainWindow,
    QMessageBox,
    QTabWidget,
)

from app.tabs_analyze import AnalyzeTab  # noqa: E402
from app.tabs_preprocess import PreprocessTab  # noqa: E402
from app.tabs_watch import WatchTab  # noqa: E402


if TYPE_CHECKING:
    from PySide6.QtGui import QCloseEvent


class MainWindow(QMainWindow):
    """The main window: one tab per pipeline stage."""

    def __init__(self) -> None:
        """Build the tabbed UI and wire cross-tab signals."""
        super().__init__()
        self.setWindowTitle("Curling pipeline — preprocess / analyze / watch")
        self.resize(1500, 950)

        self.pre_tab = PreprocessTab()
        self.analyze_tab = AnalyzeTab()
        self.watch_tab = WatchTab()

        tabs = QTabWidget()
        tabs.addTab(self.pre_tab, "Preprocess")
        tabs.addTab(self.analyze_tab, "Analyze & Label")
        tabs.addTab(self.watch_tab, "Watch Throws")
        self.setCentralWidget(tabs)

        # the watch tab's recall reads labels made in the analyze tab, so
        # refresh its stats whenever the watch tab is shown
        def on_tab_changed(i: int) -> None:
            if i == 2:
                self.watch_tab.refresh_stats()

        tabs.currentChanged.connect(on_tab_changed)

        # after preprocessing: prefill analyze + watch and jump to analyze
        self.pre_tab.run_ready.connect(self._on_run_ready)

        def on_overrides_changed() -> None:
            # model-verdict overrides in the watch tab update the browse pane
            self.analyze_tab.browse_pane.refresh_results()

        self.watch_tab.overrides_changed.connect(on_overrides_changed)

    def _on_run_ready(self, run_dir: str, clip_source: str) -> None:
        """After preprocessing: prefill analyze + watch and jump to analyze."""
        self.analyze_tab.set_run_dir_text(run_dir, clip_source)
        self.watch_tab.set_run_dir_text(run_dir)
        central = self.centralWidget()
        if isinstance(central, QTabWidget):
            central.setCurrentIndex(1)
        self.statusBar().showMessage(f"preprocessing done — {run_dir}", 10000)

    def closeEvent(self, ev: QCloseEvent) -> None:
        """Offer to pause a running batch before the window closes."""
        worker = self.analyze_tab.active_worker()
        if worker is not None:
            ret = QMessageBox.question(
                self,
                "Batch running",
                "A classification batch is still running.\n\n"
                "It will be paused and saved; in-flight requests finish first "
                "(a few seconds at most). You can resume it later from the "
                "batch table.\n\nQuit anyway?",
            )
            if ret != QMessageBox.StandardButton.Yes:
                ev.ignore()
                return
            worker.stop()
            worker.wait(120_000)
        self.analyze_tab.browse_pane.wait_loader()
        ev.accept()


def main() -> None:
    """Create the Qt application and run the event loop."""
    # Create the data dirs up front so pickers work on a fresh checkout.
    vpc.MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    vpc.RUNS_DIR.mkdir(parents=True, exist_ok=True)
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
