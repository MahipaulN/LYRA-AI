"""What the voice loop tells the UI: a status and transcript lines.

The voice loop only knows this protocol, so it runs the same with the Qt overlay
and tray, with no UI at all (tests, ``--no-ui``), or with several sinks at once.
Every method must be safe to call from any thread.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Protocol


class Status(StrEnum):
    IDLE = "idle"  # waiting for "Lyra"
    LISTENING = "listening"  # recording a request
    THINKING = "thinking"  # the Agent is working
    SPEAKING = "speaking"
    PAUSED = "paused"  # wake word off (tray menu); push-to-talk still works


STATUS_TEXT = {
    Status.IDLE: "Say “Lyra”",
    Status.LISTENING: "Listening…",
    Status.THINKING: "Thinking…",
    Status.SPEAKING: "Speaking",
    Status.PAUSED: "Paused",
}

# RGB per status: tray icon and overlay dot.
STATUS_COLOR = {
    Status.IDLE: (120, 120, 140),
    Status.LISTENING: (40, 200, 120),
    Status.THINKING: (240, 180, 40),
    Status.SPEAKING: (170, 90, 255),
    Status.PAUSED: (200, 60, 60),
}


class UiSink(Protocol):
    def set_status(self, status: Status) -> None: ...

    def add_line(self, who: str, text: str) -> None: ...  # who: "you" | "lyra" | "info"


class NullUi:
    def set_status(self, status: Status) -> None:
        pass

    def add_line(self, who: str, text: str) -> None:
        pass


class MultiUi:
    """Fan out to several sinks (e.g. overlay + tray)."""

    def __init__(self, *sinks: UiSink) -> None:
        self.sinks = sinks

    def set_status(self, status: Status) -> None:
        for s in self.sinks:
            s.set_status(status)

    def add_line(self, who: str, text: str) -> None:
        for s in self.sinks:
            s.add_line(who, text)


class RecordingUi:
    """Keeps everything it was told (tests, debugging)."""

    def __init__(self) -> None:
        self.statuses: list[Status] = []
        self.lines: list[tuple[str, str]] = []

    def set_status(self, status: Status) -> None:
        if not self.statuses or self.statuses[-1] is not status:
            self.statuses.append(status)

    def add_line(self, who: str, text: str) -> None:
        self.lines.append((who, text))
