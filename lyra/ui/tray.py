"""System tray icon (pystray): shows Lyra's state; menu to pause, stop, show the overlay, quit.

The icon is a coloured circle (grey idle, green listening, amber thinking, purple
speaking, red paused). pystray runs its own message loop, so the tray lives in a
thread of its own; ``Tray`` is a thread-safe ``UiSink``.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass

from PIL import Image, ImageDraw

from lyra.ui.status import STATUS_COLOR, STATUS_TEXT, Status

ICON_SIZE = 64


def status_icon(status: Status, size: int = ICON_SIZE) -> Image.Image:
    """A filled circle in the status colour, with a ring so it reads on light and dark taskbars."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    pad = size // 10
    draw.ellipse((pad, pad, size - pad, size - pad), fill=(*STATUS_COLOR[status], 255))
    draw.ellipse((pad, pad, size - pad, size - pad), outline=(255, 255, 255, 230), width=size // 16)
    inner = size // 3
    draw.ellipse((inner, inner, size - inner, size - inner), fill=(255, 255, 255, 200))
    return img


@dataclass
class TrayActions:
    pause: Callable[[bool], None]  # wake word off/on
    stop: Callable[[], None]  # "Lyra, stop" from the menu
    show_overlay: Callable[[bool], None]
    quit: Callable[[], None]


class Tray:
    def __init__(self, actions: TrayActions, name: str = "Lyra", hotkeys: str = "") -> None:
        import pystray

        self.actions = actions
        self.name = name
        self.paused = False
        self.overlay_on = True
        self.status = Status.IDLE
        self._icons = {s: status_icon(s) for s in Status}
        menu = pystray.Menu(
            pystray.MenuItem(lambda _: f"{name}: {STATUS_TEXT[self.status]}", None, enabled=False),
            pystray.MenuItem(hotkeys, None, enabled=False, visible=bool(hotkeys)),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Stop talking / cancel", lambda: actions.stop()),
            pystray.MenuItem(
                "Pause wake word", self._toggle_pause, checked=lambda _: self.paused
            ),
            pystray.MenuItem(
                "Show transcript overlay", self._toggle_overlay, checked=lambda _: self.overlay_on
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Quit", self._quit),
        )
        self.icon = pystray.Icon("lyra", self._icons[Status.IDLE], self._title(), menu)
        self._thread: threading.Thread | None = None

    def _title(self) -> str:
        return f"{self.name} — {STATUS_TEXT[self.status]}"

    def _toggle_pause(self) -> None:
        self.paused = not self.paused
        self.actions.pause(self.paused)

    def _toggle_overlay(self) -> None:
        self.overlay_on = not self.overlay_on
        self.actions.show_overlay(self.overlay_on)

    def _quit(self) -> None:
        self.actions.quit()

    # --- UiSink ---

    def set_status(self, status: Status) -> None:
        self.status = status
        self.icon.icon = self._icons[status]
        self.icon.title = self._title()

    def add_line(self, who: str, text: str) -> None:
        pass  # the overlay shows the transcript

    # --- lifecycle ---

    def start(self) -> None:
        self._thread = threading.Thread(target=self.icon.run, name="lyra-tray", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self.icon.stop()
