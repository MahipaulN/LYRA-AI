"""Apps: open, focus and close desktop applications by the name the user says.

Finding an app to open, in order:

1. Windows built-ins with a fixed command (notepad, calculator, settings, ...).
2. The Start menu as Windows itself lists it (``Get-StartApps``): every installed
   app, Microsoft Store apps included, launched through ``shell:AppsFolder``.
3. Start-menu shortcut files (a fallback if PowerShell is unavailable).

Spoken aliases ("vs code", "chrome") map to the Start-menu name. There is no
PATH fallback on purpose: "open regedit" must not launch arbitrary executables.

Open windows are matched to a name by their **process** (``chrome.exe``), not
their title, so "close notepad" can never close a browser tab called "Notepad
tips". Closing is graceful (the same as clicking X), so apps still ask to save;
nothing is ever killed.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from lyra.brain.registry import tool

# Windows built-ins: spoken name -> command or URI that always exists.
SYSTEM_APPS: dict[str, str] = {
    "notepad": "notepad.exe",
    "calculator": "calc.exe",
    "calc": "calc.exe",
    "paint": "mspaint.exe",
    "command prompt": "cmd.exe",
    "cmd": "cmd.exe",
    "terminal": "wt.exe",
    "windows terminal": "wt.exe",
    "powershell": "powershell.exe",
    "file explorer": "explorer.exe",
    "explorer": "explorer.exe",
    "files": "explorer.exe",
    "task manager": "taskmgr.exe",
    "control panel": "control.exe",
    "settings": "ms-settings:",
    "snipping tool": "snippingtool.exe",
    "camera": "microsoft.windows.camera:",
    "phone link": "ms-phone:",
}
KNOWN_APPS = SYSTEM_APPS  # older name, kept for callers

# Spoken name -> name as it appears in the Start menu.
ALIASES: dict[str, str] = {
    "vs code": "visual studio code",
    "vscode": "visual studio code",
    "code": "visual studio code",
    "chrome": "google chrome",
    "edge": "microsoft edge",
    "word": "word",
    "ms word": "word",
    "excel": "excel",
    "powerpoint": "powerpoint",
    "teams": "microsoft teams",
    "whatsapp": "whatsapp",
}

# Name -> process executable stem, where they differ (for focus / close).
PROCESS_NAMES: dict[str, tuple[str, ...]] = {
    "visual studio code": ("code",),
    "google chrome": ("chrome",),
    "microsoft edge": ("msedge",),
    "word": ("winword",),
    "powerpoint": ("powerpnt",),
    "calculator": ("calculatorapp", "calculator"),
    "calc": ("calculatorapp", "calculator"),
    "file explorer": ("explorer",),
    "files": ("explorer",),
    "task manager": ("taskmgr",),
    "settings": ("systemsettings",),
    "terminal": ("windowsterminal",),
    "windows terminal": ("windowsterminal",),
    "command prompt": ("cmd", "windowsterminal"),
    "camera": ("windowscamera",),
    "paint": ("mspaint",),
    "phone link": ("phoneexperiencehost",),
    "notepad++": ("notepad++",),
    "microsoft teams": ("ms-teams", "teams"),
}


class AppNotFoundError(LookupError):
    pass


def _normalize(name: str) -> str:
    name = re.sub(r"[^\w\s.+-]", " ", name.lower())
    name = re.sub(r"\b(the|app|application|please|window|windows of)\b", " ", name)
    return " ".join(name.split())


def canonical(name: str) -> str:
    key = _normalize(name)
    return ALIASES.get(key, key)


# --- the Start menu ----------------------------------------------------------------


def _start_menu_dirs() -> list[Path]:
    dirs = []
    for env in ("PROGRAMDATA", "APPDATA"):
        base = os.environ.get(env)
        if base:
            dirs.append(Path(base) / "Microsoft" / "Windows" / "Start Menu" / "Programs")
    return dirs


_SHORTCUT_EXTS = (".lnk", ".url", ".appref-ms")
_shortcut_cache: dict[tuple[Path, ...], list[tuple[str, Path]]] = {}
_start_apps_cache: list[tuple[str, str]] | None = None  # (normalized name, AppID)


def _scan_shortcuts(dirs: list[Path]) -> list[tuple[str, Path]]:
    return [
        (_normalize(p.stem), p)
        for d in dirs
        if d.is_dir()
        for p in d.rglob("*")
        if p.suffix.lower() in _SHORTCUT_EXTS
    ]


def _match(name: str, entries: list[tuple[str, object]]):
    """Exact name, then prefix, then contains; shortest name wins within a tier."""
    for match in (
        lambda s: s == name,
        lambda s: s.startswith(name),
        lambda s: re.search(rf"\b{re.escape(name)}", s) is not None,
    ):
        hits = sorted(((s, v) for s, v in entries if match(s)), key=lambda sv: len(sv[0]))
        if hits:
            return hits[0][1]
    return None


def clear_shortcut_cache() -> None:
    global _start_apps_cache
    _shortcut_cache.clear()
    _start_apps_cache = None


def find_shortcut(name: str, dirs: list[Path] | None = None) -> Path | None:
    """Best Start-menu shortcut file for ``name`` (cached; rescanned once on a miss)."""
    key = tuple(dirs if dirs is not None else _start_menu_dirs())
    cached = key in _shortcut_cache
    if not cached:
        _shortcut_cache[key] = _scan_shortcuts(list(key))
    hit = _match(name, _shortcut_cache[key])
    if hit is None and cached:
        _shortcut_cache[key] = _scan_shortcuts(list(key))
        hit = _match(name, _shortcut_cache[key])
    return hit


def _scan_start_apps() -> list[tuple[str, str]]:
    """Every app in the Start menu, Store apps included: (normalized name, AppID)."""
    if sys.platform != "win32":
        return []
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command", "Get-StartApps | ConvertTo-Json -Compress"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout
        rows = json.loads(out or "[]")
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        return []
    if isinstance(rows, dict):
        rows = [rows]
    return [(_normalize(r["Name"]), r["AppID"]) for r in rows if r.get("Name") and r.get("AppID")]


def find_start_app(name: str) -> str | None:
    """AppID of the best Start-menu match for ``name`` (cached; rescanned once on a miss)."""
    global _start_apps_cache
    cached = _start_apps_cache is not None
    if not cached:
        _start_apps_cache = _scan_start_apps()
    hit = _match(name, _start_apps_cache)
    if hit is None and cached:
        _start_apps_cache = _scan_start_apps()
        hit = _match(name, _start_apps_cache)
    return hit


def warm_up() -> None:
    """Scan the Start menu now (~2 s) so the first "open ..." isn't slow."""
    find_start_app("\0")


# --- opening -------------------------------------------------------------------------

APPS_FOLDER = "shell:AppsFolder\\"


def _launch(target: str) -> None:
    """Start ``target`` without blocking: a command, shortcut, URI or Start-menu AppID."""
    if target.startswith(APPS_FOLDER):
        subprocess.Popen(["explorer.exe", target], close_fds=True)
        return
    exe = shutil.which(target)
    if exe:
        subprocess.Popen([exe], close_fds=True)
    else:
        os.startfile(target)  # type: ignore[attr-defined]  # Windows only


def resolve_app(name: str) -> str:
    """Turn a spoken app name into something ``_launch`` can start."""
    key = _normalize(name)
    if not key:
        raise AppNotFoundError("no app name given")
    if key in SYSTEM_APPS:
        return SYSTEM_APPS[key]
    wanted = ALIASES.get(key, key)
    app_id = find_start_app(wanted)
    if app_id:
        return APPS_FOLDER + app_id
    shortcut = find_shortcut(wanted)
    if shortcut:
        return str(shortcut)
    raise AppNotFoundError(f"'{name}' isn't installed (not in the Start menu)")


# --- open windows ---------------------------------------------------------------------


@dataclass
class AppWindow:
    handle: int
    title: str
    process: str  # executable stem, lower case: "chrome", "notepad"
    minimized: bool = False


# Shell windows that are not apps.
_SKIP_CLASSES = {"Shell_TrayWnd", "Shell_SecondaryTrayWnd", "Progman", "WorkerW"}


def _is_tool_window(handle: int) -> bool:
    """Overlays and palettes (e.g. the NVIDIA overlay) mark themselves as tool windows."""
    import ctypes

    gwl_exstyle, ws_ex_toolwindow = -20, 0x80
    return bool(ctypes.windll.user32.GetWindowLongW(handle, gwl_exstyle) & ws_ex_toolwindow)


def _is_cloaked(handle: int) -> bool:
    """Suspended Store apps keep 'visible' but cloaked windows; they aren't really open."""
    import ctypes

    cloaked = ctypes.c_int(0)
    dwmwa_cloaked = 14
    ctypes.windll.dwmapi.DwmGetWindowAttribute(
        handle, dwmwa_cloaked, ctypes.byref(cloaked), ctypes.sizeof(cloaked)
    )
    return bool(cloaked.value)


def _process_name(pid: int) -> str | None:
    """Executable stem of ``pid`` ("chrome"), via QueryFullProcessImageNameW."""
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.windll.kernel32
    process_query_limited_information = 0x1000
    h = kernel32.OpenProcess(process_query_limited_information, False, pid)
    if not h:
        return None
    try:
        buf = ctypes.create_unicode_buffer(1024)
        size = wintypes.DWORD(len(buf))
        if not kernel32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)):
            return None
        return Path(buf.value).stem.lower()
    finally:
        kernel32.CloseHandle(h)


def list_windows() -> list[AppWindow]:
    """Visible top-level app windows with a title (plain Win32 ``EnumWindows``, ~ms)."""
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    handles: list[int] = []
    enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def collect(hwnd, _lparam):
        if user32.IsWindowVisible(hwnd):
            handles.append(hwnd)
        return True

    user32.EnumWindows(enum_proc(collect), 0)

    windows = []
    names: dict[int, str | None] = {}
    for handle in handles:
        length = user32.GetWindowTextLengthW(handle)
        if not length:
            continue
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(handle, buf, length + 1)
        title = buf.value.strip()
        cls = ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(handle, cls, 256)
        if (
            not title
            or cls.value in _SKIP_CLASSES
            or _is_tool_window(handle)
            or _is_cloaked(handle)
        ):
            continue
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(handle, ctypes.byref(pid))
        if pid.value not in names:
            names[pid.value] = _process_name(pid.value)
        process = names[pid.value]
        if not process:
            continue
        windows.append(AppWindow(handle, title, process, bool(user32.IsIconic(handle))))
    return windows


def _process_names(name: str) -> tuple[str, ...]:
    key = canonical(name)
    names = set(PROCESS_NAMES.get(key, ()))
    names.add(key.replace(" ", ""))
    command = SYSTEM_APPS.get(key) or SYSTEM_APPS.get(_normalize(name))
    if command and command.endswith(".exe"):
        names.add(command[:-4].lower())
    return tuple(names)


def find_windows(name: str, windows: list[AppWindow] | None = None) -> list[AppWindow]:
    """Open windows of the app called ``name``, matched by process; Store apps by title."""
    windows = list_windows() if windows is None else windows
    wanted = _process_names(name)
    hits = [w for w in windows if w.process in wanted]
    if hits:
        return hits
    # Store apps all run inside ApplicationFrameHost; their window title is the app name.
    key = canonical(name)
    return [
        w
        for w in windows
        if w.process == "applicationframehost" and _normalize(w.title).startswith(key)
    ]


def _focus(window: AppWindow) -> None:
    from pywinauto.controls.hwndwrapper import HwndWrapper

    wrapper = HwndWrapper(window.handle)
    if window.minimized:
        wrapper.restore()
    wrapper.set_focus()


def _close(window: AppWindow) -> None:
    from pywinauto.controls.hwndwrapper import HwndWrapper

    HwndWrapper(window.handle).close()  # WM_CLOSE: like clicking X; apps may ask to save


# --- tools ---------------------------------------------------------------------------------


@tool
def open_app(name: str) -> str:
    """Open (launch) a desktop application on the user's Windows PC.

    Call it once per app: "open VS Code and Spotify" is two calls.

    Args:
        name: App name as the user said it, e.g. "notepad", "spotify", "vs code".
    """
    target = resolve_app(name)
    _launch(target)
    return f"Opened {name}."


@tool
def focus_app(name: str) -> str:
    """Bring an app that is already open to the front (restoring it if minimized).

    If it isn't open, say so; open it only if the user wants that.

    Args:
        name: App name as the user said it, e.g. "chrome", "notepad".
    """
    windows = find_windows(name)
    if not windows:
        return f"{name} isn't open."
    _focus(windows[0])
    return f"Switched to {name}."


@tool
def close_app(name: str) -> str:
    """Close every window of an app, the same as clicking its X (it may ask to save).

    Args:
        name: App name as the user said it, e.g. "calculator", "chrome".
    """
    windows = find_windows(name)
    if not windows:
        return f"{name} isn't open."
    for w in windows:
        _close(w)
    n = len(windows)
    return f"Closed {name} ({n} window{'s' if n != 1 else ''})."


@tool
def list_open_apps() -> str:
    """List the apps that have windows open right now."""
    windows = list_windows()
    if not windows:
        return "No app windows are open."
    by_process: dict[str, list[str]] = {}
    for w in windows:
        by_process.setdefault(w.process, []).append(w.title)
    lines = [
        f"{proc}: {len(titles)} window(s), e.g. {titles[0][:60]!r}"
        for proc, titles in sorted(by_process.items())
    ]
    return "\n".join(lines)
