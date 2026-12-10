"""App launching: open desktop applications by the name the user says."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

from lyra.brain.registry import tool

# Spoken name -> command, executable or URI. Extend freely.
KNOWN_APPS: dict[str, str] = {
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
    "edge": "msedge.exe",
    "microsoft edge": "msedge.exe",
    "chrome": "chrome.exe",
    "google chrome": "chrome.exe",
    "vs code": "code",
    "vscode": "code",
    "visual studio code": "code",
    "spotify": "spotify:",
    "word": "winword.exe",
    "excel": "excel.exe",
    "powerpoint": "powerpnt.exe",
    "outlook": "outlook.exe",
    "snipping tool": "snippingtool.exe",
    "camera": "microsoft.windows.camera:",
    "phone link": "ms-phone:",
}


class AppNotFoundError(LookupError):
    pass


def _normalize(name: str) -> str:
    name = re.sub(r"[^\w\s.+-]", " ", name.lower())
    name = re.sub(r"\b(the|app|application|please)\b", " ", name)
    return " ".join(name.split())


def _start_menu_dirs() -> list[Path]:
    dirs = []
    for env in ("PROGRAMDATA", "APPDATA"):
        base = os.environ.get(env)
        if base:
            dirs.append(Path(base) / "Microsoft" / "Windows" / "Start Menu" / "Programs")
    return dirs


_SHORTCUT_EXTS = (".lnk", ".url", ".appref-ms")
_shortcut_cache: dict[tuple[Path, ...], list[tuple[str, Path]]] = {}


def _scan_shortcuts(dirs: list[Path]) -> list[tuple[str, Path]]:
    return [
        (_normalize(p.stem), p)
        for d in dirs
        if d.is_dir()
        for p in d.rglob("*")
        if p.suffix.lower() in _SHORTCUT_EXTS
    ]


def _match(name: str, stems: list[tuple[str, Path]]) -> Path | None:
    for match in (
        lambda s: s == name,
        lambda s: s.startswith(name),
        lambda s: name in s,
    ):
        hits = sorted((p for s, p in stems if match(s)), key=lambda p: len(p.stem))
        if hits:
            return hits[0]
    return None


def clear_shortcut_cache() -> None:
    _shortcut_cache.clear()


def find_shortcut(name: str, dirs: list[Path] | None = None) -> Path | None:
    """Best Start-menu shortcut for ``name``: exact stem match, then prefix, then contains.

    The Start-menu scan is cached; on a miss it is redone once so newly installed
    apps are still found.
    """
    key = tuple(dirs if dirs is not None else _start_menu_dirs())
    cached = key in _shortcut_cache
    if not cached:
        _shortcut_cache[key] = _scan_shortcuts(list(key))
    hit = _match(name, _shortcut_cache[key])
    if hit is None and cached:
        _shortcut_cache[key] = _scan_shortcuts(list(key))
        hit = _match(name, _shortcut_cache[key])
    return hit


def _launch(target: str) -> None:
    """Start ``target`` without blocking (exe path, shortcut or URI)."""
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
    if key in KNOWN_APPS:
        return KNOWN_APPS[key]
    # No PATH fallback on purpose: "open regedit" or "open shutdown" must not launch
    # arbitrary executables. Installed apps come from the map or Start-menu shortcuts.
    shortcut = find_shortcut(key)
    if shortcut:
        return str(shortcut)
    raise AppNotFoundError(f"couldn't find an app called '{name}'")


@tool
def open_app(name: str) -> str:
    """Open a desktop application on the user's Windows PC.

    Args:
        name: App name as the user said it, e.g. "notepad", "spotify", "vs code".
    """
    target = resolve_app(name)
    _launch(target)
    return f"Opened {name}."
