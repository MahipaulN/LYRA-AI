"""System controls: volume, brightness, lock, battery, screenshot.

Every backend call sits in a small ``_function`` so tests can replace it; the tools
themselves only turn spoken numbers into settings and settings into a short sentence.

- Volume: the default speakers through Core Audio (pycaw).
- Brightness: the laptop panel through WMI (screen-brightness-control). External
  monitors over DDC/CI may not respond; the tool says so instead of failing loudly.
- Lock: ``LockWorkStation`` (the same as Win+L). Harmless and reversible, so ``safe``.
- Screenshot: every monitor, saved as PNG in Pictures\\Screenshots (OneDrive-aware).
"""

from __future__ import annotations

import gc
import sys
import threading
from datetime import datetime
from pathlib import Path

from lyra.brain.registry import tool


def _clamp(value: float) -> int:
    return int(max(0, min(100, round(value))))


# --- volume (pycaw) --------------------------------------------------------------------


_com_threads = threading.local()


def _ensure_com() -> None:
    """Tools run in worker threads, and Core Audio and WMI need COM on the calling thread.

    Initialise it once per thread and leave it. Uninitialising while COM pointers are
    still alive makes their release fail ("Win32 exception occurred releasing IUnknown"),
    which is what screen-brightness-control does if it has to initialise COM itself.
    """
    if not getattr(_com_threads, "ready", False):
        import pythoncom  # pywin32, via screen-brightness-control; same COM as comtypes

        pythoncom.CoInitialize()
        _com_threads.ready = True


def _endpoint():
    from pycaw.pycaw import AudioUtilities

    _ensure_com()
    return AudioUtilities.GetSpeakers().EndpointVolume


def _get_volume() -> tuple[int, bool]:
    """(level 0-100, muted) of the default speakers."""
    ep = _endpoint()
    return _clamp(ep.GetMasterVolumeLevelScalar() * 100), bool(ep.GetMute())


def _set_volume(level: int) -> None:
    ep = _endpoint()
    ep.SetMasterVolumeLevelScalar(level / 100, None)
    if level > 0 and ep.GetMute():
        ep.SetMute(0, None)  # "volume to 40" while muted means "I want to hear it"


def _set_mute(muted: bool) -> None:
    _endpoint().SetMute(int(muted), None)


@tool
def get_volume() -> str:
    """Say the current speaker volume and whether it is muted."""
    level, muted = _get_volume()
    return f"Volume is {level}%" + (" (muted)." if muted else ".")


@tool
def set_volume(level: int) -> str:
    """Set the speaker volume to an exact level.

    Args:
        level: 0-100. "max" is 100, "half" is 50.
    """
    level = _clamp(level)
    _set_volume(level)
    return f"Volume set to {level}%."


@tool
def change_volume(by: int) -> str:
    """Turn the volume up or down relative to where it is now.

    Args:
        by: Percentage points; positive is louder, negative is quieter. "A bit" is
            about 10.
    """
    current, _ = _get_volume()
    level = _clamp(current + by)
    _set_volume(level)
    return f"Volume {'up' if level >= current else 'down'} to {level}%."


@tool
def mute(muted: bool = True) -> str:
    """Mute or unmute the speakers.

    Args:
        muted: True to mute, False to unmute.
    """
    _set_mute(muted)
    return "Muted." if muted else "Unmuted."


# --- brightness (screen-brightness-control) ----------------------------------------------


class BrightnessUnavailableError(RuntimeError):
    pass


def _get_brightness() -> int:
    import screen_brightness_control as sbc

    _ensure_com()
    try:
        values = sbc.get_brightness(display=0)
    except Exception as e:
        raise BrightnessUnavailableError("this screen's brightness can't be read") from e
    finally:
        gc.collect()  # free its WMI objects on this thread, not noisily at exit
    return _clamp(values[0] if isinstance(values, list) else values)


def _set_brightness(level: int) -> None:
    import screen_brightness_control as sbc

    _ensure_com()
    try:
        sbc.set_brightness(level, display=0)
    except Exception as e:
        raise BrightnessUnavailableError("this screen's brightness can't be changed") from e
    finally:
        gc.collect()


@tool
def get_brightness() -> str:
    """Say the current screen brightness."""
    return f"Brightness is {_get_brightness()}%."


@tool
def set_brightness(level: int) -> str:
    """Set the laptop screen brightness to an exact level.

    Args:
        level: 0-100. "Full" is 100.
    """
    level = _clamp(level)
    _set_brightness(level)
    return f"Brightness set to {level}%."


@tool
def change_brightness(by: int) -> str:
    """Make the screen brighter or dimmer relative to now.

    Args:
        by: Percentage points; positive is brighter, negative is dimmer. "A bit" is
            about 10.
    """
    current = _get_brightness()
    level = _clamp(current + by)
    _set_brightness(level)
    return f"Brightness {'up' if level >= current else 'down'} to {level}%."


# --- lock, battery ------------------------------------------------------------------------


def _lock_workstation() -> bool:
    import ctypes

    return bool(ctypes.windll.user32.LockWorkStation())


@tool
def lock_pc() -> str:
    """Lock the PC (like Win+L). Apps keep running; the user signs back in."""
    if not _lock_workstation():
        raise OSError("Windows refused to lock")
    return "Locked."


def _battery():
    import psutil

    return psutil.sensors_battery()


def _duration(seconds: int) -> str:
    hours, minutes = divmod(seconds // 60, 60)
    if hours and minutes:
        return f"{hours} h {minutes} min"
    return f"{hours} h" if hours else f"{minutes} min"


@tool
def battery_status() -> str:
    """Say the battery level, whether it is charging, and the time left."""
    import psutil

    b = _battery()
    if b is None:
        return "This PC has no battery."
    level = _clamp(b.percent)
    if b.power_plugged:
        return f"Battery {level}%, plugged in" + (", full." if level >= 100 else ", charging.")
    left = ""
    if b.secsleft not in (psutil.POWER_TIME_UNKNOWN, psutil.POWER_TIME_UNLIMITED):
        left = f", about {_duration(int(b.secsleft))} left"
    return f"Battery {level}%, on battery{left}."


# --- screenshot -----------------------------------------------------------------------------

_FOLDERID_PICTURES = "{33E28130-4E1E-4676-835A-98395C3BC3BB}"


def pictures_dir() -> Path:
    """The user's Pictures folder, wherever it lives (often moved into OneDrive)."""
    if sys.platform == "win32":
        import ctypes
        import uuid
        from ctypes import wintypes

        guid = uuid.UUID(_FOLDERID_PICTURES)
        buf = (ctypes.c_byte * 16).from_buffer_copy(guid.bytes_le)
        path = ctypes.c_wchar_p()
        shell32 = ctypes.windll.shell32
        shell32.SHGetKnownFolderPath.argtypes = [
            ctypes.c_void_p,
            wintypes.DWORD,
            wintypes.HANDLE,
            ctypes.POINTER(ctypes.c_wchar_p),
        ]
        if shell32.SHGetKnownFolderPath(ctypes.byref(buf), 0, None, ctypes.byref(path)) == 0:
            try:
                return Path(path.value)
            finally:
                ctypes.windll.ole32.CoTaskMemFree(path)
    return Path.home() / "Pictures"


def screenshot_dir() -> Path:
    return pictures_dir() / "Screenshots"


def _grab(path: Path) -> None:
    """Every monitor as one PNG."""
    import mss
    import mss.tools

    with mss.mss() as sct:
        shot = sct.grab(sct.monitors[0])
        mss.tools.to_png(shot.rgb, shot.size, output=str(path))


@tool
def take_screenshot() -> str:
    """Take a screenshot of the whole screen and save it in Pictures\\Screenshots."""
    folder = screenshot_dir()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"Lyra {datetime.now():%Y-%m-%d %H-%M-%S}.png"
    _grab(path)
    return f"Screenshot saved as {path.name} in {folder}."
