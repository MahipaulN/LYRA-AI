"""Global hotkeys (pynput): push-to-talk and stop, working from any app.

Hotkey strings use pynput's syntax, e.g. ``<ctrl>+<alt>+space`` (set in
``config.yaml`` under ``ui``). Callbacks run on pynput's listener thread, so they
must only hand work over (set an event, post a command).
"""

from __future__ import annotations

from collections.abc import Callable


class HotkeyError(ValueError):
    pass


def validate(combo: str) -> str:
    """Check a hotkey string parses; returns it unchanged."""
    from pynput.keyboard import HotKey

    try:
        HotKey.parse(combo)
    except ValueError as e:
        raise HotkeyError(f"bad hotkey {combo!r}: {e}") from None
    return combo


class Hotkeys:
    def __init__(self, bindings: dict[str, Callable[[], None]]) -> None:
        self.bindings = {validate(k): v for k, v in bindings.items() if k}
        self._listener = None

    def start(self) -> Hotkeys:
        if self.bindings:
            from pynput.keyboard import GlobalHotKeys

            self._listener = GlobalHotKeys(self.bindings)
            self._listener.daemon = True
            self._listener.start()
        return self

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()
            self._listener = None
