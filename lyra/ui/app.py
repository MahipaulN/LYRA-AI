"""Voice mode with the tray icon and transcript overlay (``uv run lyra voice``).

Qt must own the main thread, so the voice loop runs in a background thread with
its own asyncio loop, and the tray in a thread of its own. They meet through:

- ``ui`` (``QtUi`` + ``Tray``): the voice loop reports status and transcript lines.
- ``post``: the tray (and hotkeys) send ``Command`` events into the voice loop.

Quitting from the tray, Ctrl+C in the terminal, or the voice loop ending (mic
unplugged) shuts all three down.
"""

from __future__ import annotations

import asyncio
import signal
import threading
from collections.abc import Callable

from rich.console import Console

from lyra.config import Config
from lyra.ui.status import MultiUi
from lyra.voice.loop import Command, Event


class VoiceThread:
    """Runs ``run_voice`` in a background thread; ``send`` works once it is ready."""

    def __init__(self, config: Config, console: Console, ui, extra_ready=None) -> None:
        self.config = config
        self.console = console
        self.ui = ui
        self.extra_ready = extra_ready
        self.error: BaseException | None = None
        self._post: Callable[[Event], None] | None = None
        self.ready = threading.Event()
        self.thread = threading.Thread(target=self._main, name="lyra-voice", daemon=True)

    def _main(self) -> None:
        from lyra.voice.loop import run_voice

        def on_ready(post: Callable[[Event], None]) -> None:
            self._post = post
            self.ready.set()
            if self.extra_ready:
                self.extra_ready(post)

        try:
            asyncio.run(run_voice(self.config, self.console, self.ui, on_ready))
        except BaseException as e:  # noqa: BLE001  reported by the GUI thread
            self.error = e
        finally:
            self.ready.set()

    def start(self) -> None:
        self.thread.start()

    def send(self, command: Command) -> None:
        if self._post:
            self._post(command)


def run_with_ui(config: Config, console: Console, extra_ready=None) -> BaseException | None:
    """Start overlay + tray + voice; block until quit. Returns the voice thread's error."""
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from lyra.ui.overlay import Overlay, QtUi
    from lyra.ui.tray import Tray, TrayActions

    app = QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)  # the overlay hides and shows; keep running
    qt_ui = QtUi()
    overlay = Overlay(config.assistant.name)
    overlay.connect(qt_ui)

    voice: VoiceThread

    def quit_all() -> None:
        voice.send(Command("quit"))
        app.quit()

    hotkeys = config.ui.push_to_talk and f"Push-to-talk: {config.ui.push_to_talk}"
    tray = Tray(
        TrayActions(
            pause=lambda on: voice.send(Command("pause", on)),
            stop=lambda: voice.send(Command("stop")),
            show_overlay=lambda on: qt_ui.overlay_toggle.emit(on),
            quit=lambda: QTimer.singleShot(0, quit_all),
        ),
        config.assistant.name,
        hotkeys=hotkeys or "",
    )
    qt_ui.overlay_toggle.connect(overlay.set_enabled)
    voice = VoiceThread(config, console, MultiUi(qt_ui, tray), extra_ready)

    # The voice loop ended by itself (quit, mic error): close the GUI too.
    watchdog = QTimer()
    watchdog.timeout.connect(lambda: None if voice.thread.is_alive() else app.quit())
    watchdog.start(500)
    # Let Ctrl+C in the terminal reach Python while Qt's loop runs.
    signal.signal(signal.SIGINT, lambda *_: QTimer.singleShot(0, quit_all))
    ticker = QTimer()
    ticker.timeout.connect(lambda: None)
    ticker.start(200)

    tray.start()
    voice.start()
    overlay.on_line("info", "Starting up…")
    try:
        app.exec()
    finally:
        tray.stop()
        voice.send(Command("quit"))
        voice.thread.join(5.0)
    return voice.error
