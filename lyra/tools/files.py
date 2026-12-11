"""Files: find, open, move, zip and list - only inside ``safety.allowed_folders``.

Every path the model gives goes through :func:`resolve`:

- ``~/Desktop/x`` and bare names like ``Downloads/report.pdf`` or ``report.pdf`` are
  turned into real paths (Desktop and Documents may live in OneDrive).
- The result is fully resolved (``..``, symlinks and junctions followed) and must sit
  inside an allowed folder, and never inside LYRA's own project folder (her code and
  ``.env``). Anything else is refused before the file system is touched.

Opening a program, script or shortcut is refused: "open" means documents and folders,
never running code. Deleting is not here; it goes to the Recycle Bin with the action
log (#23).
"""

from __future__ import annotations

import fnmatch
import os
import re
import shutil
import time
import zipfile
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path

from lyra.brain.registry import ToolError, tool
from lyra.config import PROJECT_ROOT
from lyra.winpaths import expand_user_path


class FileAccessError(ToolError):
    """A path outside the allowed folders, a missing file, or a refused action."""


# File types that run code when "opened".
RUNNABLE = {
    ".exe", ".com", ".bat", ".cmd", ".ps1", ".psm1", ".vbs", ".vbe", ".js", ".jse",
    ".wsf", ".wsh", ".msi", ".msp", ".scr", ".hta", ".cpl", ".reg", ".lnk", ".url",
    ".appref-ms", ".py", ".pyw", ".jar", ".dll", ".sys", ".inf", ".msc", ".pif",
    ".application", ".website", ".settingcontent-ms", ".chm", ".diagcab", ".gadget",
    ".xll", ".ws", ".wsc", ".sct", ".shb", ".scf", ".library-ms", ".search-ms",
}  # fmt: skip

# Folders never searched: huge, hidden or not the user's files.
SKIP_DIRS = {"node_modules", "__pycache__", ".venv", "venv", "site-packages", "$recycle.bin"}

_allowed: list[Path] | None = None


def configure(folders: Iterable[Path | str]) -> None:
    """Set the allowed folders (the Agent passes ``config.safety.resolved_folders()``)."""
    global _allowed
    _allowed = [Path(f).resolve() for f in folders]


def allowed_folders() -> list[Path]:
    global _allowed
    if _allowed is None:
        from lyra.config import load_config

        _allowed = load_config().safety.resolved_folders()
    return _allowed


def _inside(path: Path, root: Path) -> bool:
    return path == root or path.is_relative_to(root)


def check_allowed(path: Path) -> Path:
    """``path`` (already resolved) if LYRA may touch it, else FileAccessError."""
    if _inside(path, PROJECT_ROOT.resolve()):
        raise FileAccessError("that is inside LYRA's own project folder, which is off limits")
    roots = allowed_folders()
    if not any(_inside(path, r) for r in roots):
        names = ", ".join(r.name for r in roots) or "none configured"
        raise FileAccessError(f"{path} is outside the allowed folders ({names})")
    return path


def resolve(path: str, *, must_exist: bool = True) -> Path:
    """Spoken/relative/absolute path -> a real path inside an allowed folder."""
    raw = path.strip().strip('"').strip("'")
    if not raw:
        raise FileAccessError("no path given")
    p = expand_user_path(raw)
    if not p.is_absolute():
        roots = allowed_folders()
        if not roots:
            raise FileAccessError("no allowed folders are configured")
        named = [r for r in roots if r.name.lower() == p.parts[0].lower()]
        if named:  # "Downloads/report.pdf"
            p = named[0].joinpath(*p.parts[1:])
        else:  # "report.pdf": the first allowed folder that has it
            candidates = [r / p for r in roots]
            p = next((c for c in candidates if c.exists()), candidates[0])
    p = check_allowed(p.resolve())
    if must_exist and not p.exists():
        raise FileAccessError(f"{raw} doesn't exist (use find_files to look for it)")
    return p


def _is_root(path: Path) -> bool:
    return any(path == r for r in allowed_folders())


def _size(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def _describe(p: Path) -> str:
    st = p.stat()
    when = datetime.fromtimestamp(st.st_mtime).strftime("%d %b %Y %H:%M")
    kind = "folder" if p.is_dir() else _size(st.st_size)
    return f"{p} ({kind}, modified {when})"


# --- find ---------------------------------------------------------------------------------


def _matcher(query: str):
    q = query.strip().lower()
    if any(c in q for c in "*?["):
        return lambda name: fnmatch.fnmatch(name.lower(), q)
    words = re.findall(r"\w+", q)

    def match(name: str) -> bool:
        flat = re.sub(r"[_\-.\s]+", " ", name.lower())
        return all(w in flat for w in words)

    return match


def _is_link(entry: os.DirEntry | Path) -> bool:
    """Symlink or NTFS junction (``is_dir`` is True for junctions even without following)."""
    return entry.is_symlink() or entry.is_junction()


def walk(roots: list[Path], match, *, limit: int, budget_s: float = 3.0) -> list[Path]:
    """Matching files and folders under ``roots``, pruning hidden and bulky folders."""
    deadline = time.monotonic() + budget_s
    project = PROJECT_ROOT.resolve()
    found: list[Path] = []
    stack = list(reversed(roots))
    while stack and time.monotonic() < deadline and len(found) < limit * 20:
        folder = stack.pop()
        try:
            entries = list(os.scandir(folder))
        except OSError:
            continue
        for e in entries:
            name = e.name
            if name.startswith((".", "~$")) or name.lower() in {"desktop.ini", "thumbs.db"}:
                continue
            if match(name):
                found.append(Path(e.path))
            if (
                e.is_dir(follow_symlinks=False)
                and not _is_link(e)  # a junction could lead out of the allowed folders
                and name.lower() not in SKIP_DIRS
                and Path(e.path) != project
            ):
                stack.append(Path(e.path))
    return found


@tool
def find_files(name: str, folder: str = "") -> str:
    """Find files or folders by name in the user's allowed folders, newest first.

    Args:
        name: Words from the file name ("tax invoice"), or a pattern ("*.pdf").
        folder: Optional folder to search, e.g. "Downloads". Empty searches every
            allowed folder (Desktop, Documents, Downloads).
    """
    roots = [resolve(folder)] if folder.strip() else allowed_folders()
    limit = 10
    hits = walk(roots, _matcher(name), limit=limit)
    if not hits:
        return f"No files matching '{name}' in {', '.join(r.name for r in roots)}."
    hits.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)
    lines = [_describe(p) for p in hits[:limit] if p.exists()]
    more = f"\n(+{len(hits) - limit} more)" if len(hits) > limit else ""
    return "\n".join(lines) + more


@tool
def list_folder(path: str) -> str:
    """List what is inside a folder (folders first, then files, newest first).

    Args:
        path: Folder, e.g. "Downloads" or a full path.
    """
    folder = resolve(path)
    if not folder.is_dir():
        raise FileAccessError(f"{folder.name} is a file, not a folder")
    items = [p for p in folder.iterdir() if not p.name.startswith(".")]
    items.sort(key=lambda p: (not p.is_dir(), -p.stat().st_mtime))
    if not items:
        return f"{folder} is empty."
    shown = "\n".join(_describe(p) for p in items[:30])
    more = f"\n(+{len(items) - 30} more)" if len(items) > 30 else ""
    return f"{folder}:\n{shown}{more}"


# --- open ---------------------------------------------------------------------------------


def _startfile(path: Path) -> None:
    os.startfile(path)  # type: ignore[attr-defined]  # Windows only


@tool
def open_file(path: str) -> str:
    """Open a document, picture, video or folder with its usual app.

    Programs, scripts and shortcuts are never opened.

    Args:
        path: Full path, or a name inside an allowed folder ("Downloads/bill.pdf").
    """
    p = resolve(path)
    if p.is_file() and p.suffix.lower() in RUNNABLE:
        raise FileAccessError(f"{p.name} is a program or script; I only open documents")
    _startfile(p)
    return f"Opened {p.name}."


# --- move, folders ----------------------------------------------------------------------------


@tool
def move_file(source: str, destination: str) -> str:
    """Move (or rename) a file or folder. Never overwrites an existing file.

    Args:
        source: The file or folder to move.
        destination: A folder to move it into ("Documents/Taxes"), or a full new path
            to rename it.
    """
    src = resolve(source)
    if _is_root(src):
        raise FileAccessError(f"{src.name} is an allowed folder itself; it stays put")
    dest = resolve(destination, must_exist=False)
    if dest.is_dir():
        dest = check_allowed(dest / src.name)
    if dest.exists():
        raise FileAccessError(f"{dest} already exists; pick another name")
    if not dest.parent.is_dir():
        raise FileAccessError(f"folder {dest.parent} doesn't exist (make_folder can create it)")
    if src.is_dir() and _inside(dest, src):
        raise FileAccessError("can't move a folder into itself")
    shutil.move(src, dest)
    return f"Moved {src.name} to {dest}."


@tool
def make_folder(path: str) -> str:
    """Create a new folder (and any missing parents) inside an allowed folder.

    Args:
        path: The new folder, e.g. "Documents/Taxes 2026".
    """
    p = resolve(path, must_exist=False)
    if p.exists():
        return f"{p} already exists."
    p.mkdir(parents=True)
    return f"Created {p}."


# --- zip ----------------------------------------------------------------------------------------


def _unique(path: Path) -> Path:
    n, candidate = 2, path
    while candidate.exists():
        candidate = path.with_name(f"{path.stem} ({n}){path.suffix}")
        n += 1
    return candidate


def _zip_members(src: Path) -> list[Path]:
    """Files under ``src``, never following a link or junction out of the folder."""
    if src.is_file():
        return [src]
    out, stack = [], [src]
    while stack:
        for p in sorted(stack.pop().iterdir()):
            if _is_link(p):
                continue
            if p.is_dir():
                stack.append(p)
            elif p.is_file():
                out.append(p)
    return sorted(out)


@tool
def zip_files(paths: list[str], zip_name: str = "") -> str:
    """Zip files and/or folders into one .zip next to the first item.

    Args:
        paths: Files or folders to put in the zip.
        zip_name: Name for the zip ("photos"); default is the first item's name.
    """
    if not paths:
        raise FileAccessError("nothing to zip")
    sources = [resolve(p) for p in paths]
    stem = Path(zip_name).stem if zip_name.strip() else sources[0].stem
    out = check_allowed(_unique(sources[0].parent / f"{stem}.zip"))
    count = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for src in sources:
            for m in _zip_members(src):
                if m != out:
                    zf.write(m, m.relative_to(src.parent))
                    count += 1
    return f"Zipped {count} file{'s' if count != 1 else ''} into {out} ({_size(out.stat().st_size)})."
