"""Reusable GUI widgets: video player, frame strip, throw timeline."""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

from PySide6.QtCore import QPoint, QSize, Qt, QUrl, Signal
from PySide6.QtGui import (
    QColor,
    QIcon,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QPixmap,
)
from PySide6.QtMultimedia import QMediaPlayer
from PySide6.QtMultimediaWidgets import QVideoWidget
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSlider,
    QToolTip,
    QVBoxLayout,
    QWidget,
)


def fmt_time(ms: int) -> str:
    """Format milliseconds as H:MM:SS (or M:SS below one hour)."""
    s = max(0, ms) // 1000
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


class VideoPlayerWidget(QWidget):
    """QMediaPlayer-backed player with play/pause, seek slider and speed combo.

    Used both for 5 s clips (browse pane) and the full source video (watch
    tab).
    """

    positionChanged = Signal(int)  # ms

    def __init__(
        self,
        speeds: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0),
        parent: QWidget | None = None,
    ) -> None:
        """Build the player UI; `speeds` are the playback-rate options."""
        super().__init__(parent)
        self._speeds = speeds
        self._media = QMediaPlayer(self)
        self._video = QVideoWidget()
        self._btn = QPushButton("Play")
        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._speed = QComboBox()
        for r in speeds:
            self._speed.addItem(f"{r:g}x", r)
        self._time = QLabel("--:-- / --:--")
        self._status = QLabel("")

        lay = QVBoxLayout(self)
        lay.addWidget(self._video, 1)
        row = QHBoxLayout()
        row.addWidget(self._btn)
        row.addWidget(self._slider, 1)
        row.addWidget(self._speed)
        row.addWidget(self._time)
        lay.addLayout(row)
        lay.addWidget(self._status)

        self._media.setVideoOutput(self._video)
        self._btn.clicked.connect(self.toggle_playback)
        self._slider.sliderMoved.connect(self._media.setPosition)
        self._speed.currentIndexChanged.connect(
            lambda i: self._media.setPlaybackRate(self._speed.itemData(i))
        )
        self._media.positionChanged.connect(self._on_position)
        self._media.durationChanged.connect(self._on_duration)
        self._media.mediaStatusChanged.connect(self._on_status)
        self._media.errorOccurred.connect(self._on_error)

    # -- API -----------------------------------------------------------

    def load(self, path: Path) -> None:
        """Load a media file for playback (resets position and labels)."""
        self._status.setText(Path(path).name)
        self._btn.setText("Play")
        self._slider.setValue(0)
        self._time.setText("--:-- / --:--")
        self._media.setSource(QUrl.fromLocalFile(str(Path(path).resolve())))

    def stop(self) -> None:
        """Stop playback (the loaded media is kept)."""
        self._media.stop()

    def is_playing(self) -> bool:
        """True if the player is currently playing."""
        return (
            self._media.playbackState()
            == QMediaPlayer.PlaybackState.PlayingState
        )

    def set_playing(self, *, playing: bool) -> None:
        """Idempotent play/pause (unlike toggle_playback).

        Seek handlers use it to keep the current state across a seek.
        """
        if playing == self.is_playing():
            return
        if playing:
            self._media.play()
            self._btn.setText("Pause")
        else:
            self._media.pause()
            self._btn.setText("Play")

    def toggle_playback(self) -> None:
        """Toggle play/pause."""
        self.set_playing(playing=not self.is_playing())

    def seek_ms(self, ms: int) -> None:
        """Seek to an absolute position in milliseconds."""
        self._media.setPosition(int(ms))

    def position_ms(self) -> int:
        """The current playback position in milliseconds."""
        return int(self._media.position())

    def duration_ms(self) -> int:
        """The loaded media's duration in milliseconds (0 if unknown)."""
        return int(self._media.duration())

    # -- signal handlers ----------------------------------------------

    def _on_position(self, pos: int) -> None:
        """Keep the slider and time label in sync with playback."""
        if not self._slider.isSliderDown():
            self._slider.setValue(int(pos))
        self._time.setText(
            f"{fmt_time(pos)} / {fmt_time(self._media.duration())}"
        )
        self.positionChanged.emit(int(pos))

    def _on_duration(self, dur: int) -> None:
        """Set the slider range once the media duration is known."""
        self._slider.setRange(0, max(0, int(dur)))

    def _on_status(self, status: QMediaPlayer.MediaStatus) -> None:
        """Reset the play button label when the media ends."""
        if status == QMediaPlayer.MediaStatus.EndOfMedia:
            self._btn.setText("Play")

    def _on_error(self, _err: QMediaPlayer.Error, message: str) -> None:
        """Show a playback error in the status label."""
        self._status.setText(f"playback error: {message}")


class FrameStrip(QListWidget):
    """Horizontal filmstrip of a clip's frame_*.jpg thumbnails."""

    frameClicked = Signal(int)  # index into the current frames list

    ICON_W, ICON_H = 160, 90

    def __init__(self, parent: QWidget | None = None) -> None:
        """Build an empty filmstrip in icon mode."""
        super().__init__(parent)
        self.setViewMode(QListWidget.ViewMode.IconMode)
        self.setIconSize(QSize(self.ICON_W, self.ICON_H))
        self.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.setSpacing(4)
        self.setUniformItemSizes(True)
        self._frames: list[Path] = []
        self.itemClicked.connect(self._on_click)

    def set_frames(self, frames: list[Path]) -> None:
        """Set the strip's thumbnails to `frames` (reloaded from disk)."""
        self.clear()
        self._frames = list(frames)
        for f in self._frames:
            pm = QPixmap(str(f))
            if not pm.isNull():
                pm = pm.scaled(
                    self.ICON_W,
                    self.ICON_H,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            self.addItem(QListWidgetItem(QIcon(pm), f.name))

    def frame_at(self, i: int) -> Path | None:
        """The frame file at index i, or None if out of range."""
        return self._frames[i] if 0 <= i < len(self._frames) else None

    def _on_click(self, item: QListWidgetItem) -> None:
        """Emit frameClicked with the clicked item's index."""
        self.frameClicked.emit(self.row(item))


# Marker colors / kinds for ThrowTimeline.
MARKER_THROW = "throw"  # effective throw (model yes, or overridden to yes)
MARKER_OVERRIDDEN_YES = "ovr_yes"
MARKER_EXCLUDED = "excluded"  # model-yes excluded by an override


class ThrowTimeline(QWidget):
    """A bar over the full video duration with a tick per throw.

    Click/drag seeks. Markers: green = effective throw, blue = overridden to
    yes (model said no), grey = model-yes excluded by an override.
    """

    seekRequested = Signal(int)  # ms

    COLORS: ClassVar[dict[str, QColor]] = {
        MARKER_THROW: QColor("#2e9e4f"),
        MARKER_OVERRIDDEN_YES: QColor("#3b7dd8"),
        MARKER_EXCLUDED: QColor("#8a8f98"),
    }

    def __init__(self, parent: QWidget | None = None) -> None:
        """Build an empty timeline (no duration, no markers)."""
        super().__init__(parent)
        self.setMinimumHeight(46)
        self._duration_ms = 0
        self._position_ms = 0
        # markers: list of (pos_ms, kind, tooltip)
        self._markers: list[tuple[int, str, str]] = []

    def set_range(self, duration_ms: int) -> None:
        """Set the full-video duration the bar spans."""
        self._duration_ms = max(0, int(duration_ms))
        self.update()

    def set_position(self, ms: int) -> None:
        """Update the played-position fill (only repaints on change)."""
        if ms != self._position_ms:
            self._position_ms = int(ms)
            self.update()

    def set_markers(self, markers: list[tuple[int, str, str]]) -> None:
        """Replace the throw markers (pos_ms, kind, tooltip triples)."""
        self._markers = sorted(markers, key=lambda m: m[0])
        self.update()

    # -- interaction ----------------------------------------------------

    def _ms_at(self, x: int) -> int:
        """Map a pixel x position to milliseconds within the duration."""
        w = self.width()
        if self._duration_ms <= 0 or w <= 0:
            return 0
        frac = min(1.0, max(0.0, x / w))
        return int(frac * self._duration_ms)

    def mousePressEvent(self, ev: QMouseEvent) -> None:
        """Seek on a left-button press."""
        if ev.button() == Qt.MouseButton.LeftButton and self._duration_ms > 0:
            x = int(ev.position().x())
            self.seekRequested.emit(self._ms_at(x))

    def mouseMoveEvent(self, ev: QMouseEvent) -> None:
        """Seek while dragging; otherwise show the nearest marker's tooltip."""
        x = int(ev.position().x())
        if ev.buttons() & Qt.MouseButton.LeftButton and self._duration_ms > 0:
            self.seekRequested.emit(self._ms_at(x))
        else:
            self._hover_tooltip(x)

    def _hover_tooltip(self, x: int) -> None:
        """Show a tooltip for the marker nearest to x (within ~8 px)."""
        if not self._markers or self._duration_ms <= 0:
            return
        best = None
        for pos_ms, _kind, tip in self._markers:
            mx = int(pos_ms / self._duration_ms * self.width())
            close_enough = abs(mx - x) <= 8
            closer = best is None or abs(mx - x) < abs(best[0] - x)
            if close_enough and closer:
                best = (mx, tip)
        if best:
            pos = self.mapToGlobal(QPoint(x, self.height()))
            QToolTip.showText(pos, best[1], self)

    # -- painting -------------------------------------------------------

    def paintEvent(self, _ev: QPaintEvent) -> None:
        """Draw the bar, the played-position fill, and the throw markers."""
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        bar_y, bar_h = 18, 10

        # background bar
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#2b3038"))
        p.drawRoundedRect(0, bar_y, w, bar_h, 5, 5)
        # progress fill
        if self._duration_ms > 0:
            fw = int(self._position_ms / self._duration_ms * w)
            if fw > 0:
                p.setBrush(QColor("#5a6472"))
                p.drawRoundedRect(0, bar_y, max(fw, 8), bar_h, 5, 5)

        # markers (ticks spanning the full height)
        if self._duration_ms > 0:
            for pos_ms, kind, _tip in self._markers:
                x = int(pos_ms / self._duration_ms * w)
                color = self.COLORS.get(kind, self.COLORS[MARKER_THROW])
                pen = QPen(color, 2 if kind != MARKER_EXCLUDED else 1)
                p.setPen(pen)
                top = 4 if kind == MARKER_EXCLUDED else 0
                tick_len = 6 if kind != MARKER_EXCLUDED else 2
                p.drawLine(x, top, x, bar_y + bar_h + tick_len)

        # time labels at both ends
        p.setPen(QColor("#aab2bd"))
        p.drawText(0, h - 4, fmt_time(0))
        end_text = fmt_time(self._duration_ms)
        end_x = w - p.fontMetrics().horizontalAdvance(end_text)
        p.drawText(end_x, h - 4, end_text)
        p.end()
