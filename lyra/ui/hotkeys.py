"""Global hotkeys (pynput): listen mode, push-to-talk and stop, working from any app.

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


VK_CODES = {chr(c): c for c in range(ord("A"), ord("Z") + 1)}  # Windows virtual keys


def parse_ctrl_key(combo: str) -> int:
    """``"<ctrl>+l"`` -> the letter's virtual-key code (case doesn't matter)."""
    parts = [p.strip().lower() for p in combo.split("+")]
    if len(parts) != 2 or parts[0] != "<ctrl>" or len(parts[1]) != 1:
        raise HotkeyError(f"bad hotkey {combo!r}: expected <ctrl>+<letter>")
    vk = VK_CODES.get(parts[1].upper())
    if vk is None:
        raise HotkeyError(f"bad hotkey {combo!r}: expected <ctrl>+<letter>")
    return vk


class CtrlKey:
    """Ctrl + one letter, matched by key code, so Caps Lock / Shift don't matter.

    pynput's ``GlobalHotKeys`` matches characters, and with Ctrl held (or Caps Lock
    on) Windows reports odd ones, so ``<ctrl>+l`` is matched here by the L key's
    code instead. Fires once per press; holding the key down doesn't repeat it.
    The key still reaches the focused app (nothing is swallowed).
    """

    def __init__(self, combo: str, callback: Callable[[], None]) -> None:
        self.vk = parse_ctrl_key(combo)
        self.callback = callback
        self._ctrl: set[object] = set()
        self._down = False  # the letter is held: ignore auto-repeat
        self._listener = None

    @staticmethod
    def _is_ctrl(key) -> bool:
        from pynput.keyboard import Key

        return key in (Key.ctrl, Key.ctrl_l, Key.ctrl_r)

    def on_press(self, key, injected: bool = False) -> None:
        if key is None:
            return
        if self._is_ctrl(key):
            self._ctrl.add(key)
        elif getattr(key, "vk", None) == self.vk and self._ctrl and not self._down:
            self._down = True
            self.callback()

    def on_release(self, key, injected: bool = False) -> None:
        if key is None:
            return
        if self._is_ctrl(key):
            self._ctrl.discard(key)
        elif getattr(key, "vk", None) == self.vk:
            self._down = False

    def start(self) -> CtrlKey:
        from pynput.keyboard import Listener

        self._listener = Listener(on_press=self.on_press, on_release=self.on_release)
        self._listener.daemon = True
        self._listener.start()
        return self

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()
            self._listener = None
