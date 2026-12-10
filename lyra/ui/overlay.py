"""Transcript overlay (PySide6): a small always-on-top card above the taskbar.

Shows a status dot ("Say Lyra", "Listening...", ...) and the last few lines of
the conversation. It ignores the mouse (clicks go to the window underneath) and
fades out after a few idle seconds; it comes back when Lyra wakes.

``QtUi`` is the thread-safe ``UiSink``: the voice loop calls it from its own
threads, and Qt signals carry the updates to the GUI thread.
"""

from __future__ import annotations

import html
from collections import deque

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QGuiApplication
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

from lyra.ui.status import STATUS_COLOR, STATUS_TEXT, Status

MAX_LINES = 3
HIDE_AFTER_MS = 6000  # idle this long -> fade out
WIDTH = 520


class QtUi(QObject):
    """UiSink that is safe to call from any thread (signals queue into the GUI thread)."""

    status_changed = Signal(str)
    line_added = Signal(str, str)
    overlay_toggle = Signal(bool)  # tray menu -> overlay (GUI thread)

    def set_status(self, status: Status) -> None:
        self.status_changed.emit(str(status))

    def add_line(self, who: str, text: str) -> None:
        self.line_added.emit(who, text)


def elide(text: str, limit: int = 140) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


class Overlay(QWidget):
    def __init__(self, name: str = "Lyra") -> None:
        super().__init__(
            None,
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool  # no taskbar button
            | Qt.WindowType.WindowTransparentForInput,
        )
        self.name = name
        self.enabled = True
        self.status = Status.IDLE
        self.lines: deque[tuple[str, str]] = deque(maxlen=MAX_LINES)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setFixedWidth(WIDTH)

        self.card = card = QWidget(self)
        card.setObjectName("card")
        card.setStyleSheet(
            "#card { background: rgba(20, 20, 28, 215); border-radius: 14px; }"
            "QLabel { color: #e8e8f0; }"
        )
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(card)

        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 10, 16, 12)
        layout.setSpacing(4)
        header = QHBoxLayout()
        self.dot = QLabel("●")
        self.dot.setFont(QFont("Segoe UI", 12))
        self.title = QLabel()
        self.title.setFont(QFont("Segoe UI Semibold", 10))
        header.addWidget(self.dot)
        header.addWidget(self.title, 1)
        layout.addLayout(header)
        self.body = QLabel()
        self.body.setWordWrap(True)
        self.body.setTextFormat(Qt.TextFormat.RichText)
        self.body.setFont(QFont("Segoe UI", 10))
        layout.addWidget(self.body)

        self.hide_timer = QTimer(self)
        self.hide_timer.setSingleShot(True)
        self.hide_timer.timeout.connect(self._idle_hide)
        self._render()

    def connect(self, ui: QtUi) -> None:
        ui.status_changed.connect(lambda s: self.on_status(Status(s)))
        ui.line_added.connect(self.on_line)

    # --- updates (GUI thread) ---

    def on_status(self, status: Status) -> None:
        self.status = status
        self._render()
        if status in (Status.IDLE, Status.PAUSED):
            self.hide_timer.start(HIDE_AFTER_MS)
        else:
            self.hide_timer.stop()
            self.show_now()

    def on_line(self, who: str, text: str) -> None:
        self.lines.append((who, text))
        self._render()
        self.show_now()
        if self.status in (Status.IDLE, Status.PAUSED):
            self.hide_timer.start(HIDE_AFTER_MS)

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled
        if not enabled:
            self.hide()

    def show_now(self) -> None:
        if not self.enabled:
            return
        self.show()
        self._fit()

    def _fit(self) -> None:
        """Resize to the text: word-wrapped labels need the layout re-run at the fixed width."""
        self.card.layout().invalidate()
        self.layout().invalidate()
        self.resize(WIDTH, self.card.layout().totalHeightForWidth(WIDTH))
        self._place()

    def _idle_hide(self) -> None:
        if self.status in (Status.IDLE, Status.PAUSED):
            self.hide()

    # --- drawing ---

    def _render(self) -> None:
        r, g, b = STATUS_COLOR[self.status]
        self.dot.setStyleSheet(f"color: {QColor(r, g, b).name()};")
        self.title.setText(f"{self.name} — {STATUS_TEXT[self.status]}")
        rows = []
        for who, text in self.lines:
            label = {"you": "You", "lyra": self.name}.get(who, "")
            color = {"you": "#8fd3ff", "lyra": "#d7b8ff"}.get(who, "#a0a0b0")
            prefix = f"<b style='color:{color}'>{label}:</b> " if label else ""
            safe = html.escape(elide(text), quote=False)
            rows.append(f"{prefix}{safe}")
        self.body.setText("<br>".join(rows))
        self.body.setVisible(bool(rows))
        if self.isVisible():
            self._fit()

    def _place(self) -> None:
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            return
        area = screen.availableGeometry()  # excludes the taskbar
        self.move(area.center().x() - self.width() // 2, area.bottom() - self.height() - 24)
