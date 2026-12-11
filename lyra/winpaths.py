"""Where Windows really keeps the user's folders.

Desktop, Documents and Pictures are often moved into OneDrive, so ``~/Desktop`` may
not exist while ``C:\\Users\\<you>\\OneDrive\\Desktop`` is the real one. Ask the shell
(``SHGetKnownFolderPath``) instead of guessing.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Folder name -> Windows KNOWNFOLDERID.
KNOWN_FOLDERS: dict[str, str] = {
    "desktop": "{B4BFCC3A-DB2C-424C-B029-7FE99A87C641}",
    "documents": "{FDD39AD0-238F-46AF-ADB4-6C85480369C7}",
    "downloads": "{374DE290-123F-4565-9164-39C4925E467B}",
    "pictures": "{33E28130-4E1E-4676-835A-98395C3BC3BB}",
    "music": "{4BD8D571-6D19-48D3-BE97-422220080E43}",
    "videos": "{18989B1D-99B5-455B-841C-AB7C74E4DDFC}",
}


def known_folder(name: str) -> Path:
    """Real path of a standard user folder ("Desktop", "Downloads", ...)."""
    key = name.lower()
    fallback = Path.home() / name.capitalize()
    if sys.platform != "win32" or key not in KNOWN_FOLDERS:
        return fallback
    import ctypes
    import uuid
    from ctypes import wintypes

    guid = (ctypes.c_byte * 16).from_buffer_copy(uuid.UUID(KNOWN_FOLDERS[key]).bytes_le)
    out = ctypes.c_wchar_p()
    fn = ctypes.windll.shell32.SHGetKnownFolderPath
    fn.argtypes = [ctypes.c_void_p, wintypes.DWORD, wintypes.HANDLE, ctypes.POINTER(ctypes.c_wchar_p)]
    if fn(ctypes.byref(guid), 0, None, ctypes.byref(out)) != 0:
        return fallback
    try:
        return Path(out.value)
    finally:
        ctypes.windll.ole32.CoTaskMemFree(out)


def expand_user_path(path: str) -> Path:
    """``~/Desktop/x`` -> the real Desktop + ``x``; other paths just expand ``~``."""
    parts = Path(path).parts
    if len(parts) >= 2 and parts[0] == "~" and parts[1].lower() in KNOWN_FOLDERS:
        return known_folder(parts[1]).joinpath(*parts[2:])
    return Path(path).expanduser()
