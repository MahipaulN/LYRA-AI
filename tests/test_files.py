import asyncio
import os
import sys
import time
import zipfile
from pathlib import Path

import pytest

from lyra.brain.registry import REGISTRY, Risk
from lyra.config import PROJECT_ROOT, SafetyConfig
from lyra.tools import files
from lyra.winpaths import expand_user_path, known_folder


@pytest.fixture
def home(tmp_path: Path, monkeypatch) -> Path:
    """Fake allowed folders: Documents and Downloads with a few files; 'outside' is not allowed."""
    docs, downloads, outside = tmp_path / "Documents", tmp_path / "Downloads", tmp_path / "outside"
    for d in (docs, downloads, outside):
        d.mkdir()
    (docs / "Tax Invoice 2026.pdf").write_text("invoice")
    (docs / "notes.txt").write_text("notes")
    (docs / "Trips").mkdir()
    (docs / "Trips" / "goa_tax_receipt.jpg").write_text("jpg")
    (docs / ".hidden").mkdir()
    (docs / ".hidden" / "tax secret.txt").write_text("x")
    (docs / "node_modules").mkdir()
    (docs / "node_modules" / "tax.js").write_text("x")
    (downloads / "setup.exe").write_text("MZ")
    (downloads / "bill.pdf").write_text("bill")
    (outside / "private.txt").write_text("nope")
    files.configure([docs, downloads])
    opened: list[Path] = []
    monkeypatch.setattr(files, "_startfile", opened.append)
    monkeypatch.setattr(files, "_opened", opened, raising=False)
    yield tmp_path
    files._allowed = None


def test_tools_registered_safe():
    for name in ("find_files", "list_folder", "open_file", "move_file", "make_folder", "zip_files"):
        assert REGISTRY.get(name).risk is Risk.SAFE, name


# --- resolve / allowed folders -----------------------------------------------------------


def test_resolve_relative_names(home):
    assert files.resolve("Downloads/bill.pdf") == (home / "Downloads" / "bill.pdf").resolve()
    assert files.resolve("bill.pdf") == (home / "Downloads" / "bill.pdf").resolve()
    assert files.resolve("documents") == (home / "Documents").resolve()


@pytest.mark.parametrize(
    "bad",
    [
        "outside/private.txt",
        "Documents/../outside/private.txt",
        "C:/Windows/System32/drivers/etc/hosts",
    ],
)
def test_nothing_outside_allowed_folders(home, bad):
    if bad.startswith("outside"):
        bad = str(home / bad)
    with pytest.raises(files.FileAccessError, match="outside the allowed folders"):
        files.resolve(bad)


def test_lyra_project_folder_is_off_limits(home):
    files.configure([PROJECT_ROOT.parent])  # e.g. Desktop, which holds the repo
    with pytest.raises(files.FileAccessError, match="project folder"):
        files.resolve(str(PROJECT_ROOT / ".env"), must_exist=False)


def junction(link: Path, target: Path) -> None:
    import subprocess

    subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True
    )


windows_only = pytest.mark.skipif(sys.platform != "win32", reason="junctions are Windows-only")


@windows_only
def test_junction_out_of_allowed_folder_is_refused(home):
    junction(home / "Documents" / "sneaky", home / "outside")
    with pytest.raises(files.FileAccessError, match="outside"):
        files.resolve("Documents/sneaky/private.txt")


@windows_only
def test_find_does_not_follow_junctions_out(home):
    junction(home / "Documents" / "sneaky", home / "outside")
    assert files.find_files("private").startswith("No files matching")


@windows_only
def test_zip_does_not_follow_junctions_out(home):
    junction(home / "Documents" / "Trips" / "sneaky", home / "outside")
    files.zip_files(["Documents/Trips"])
    with zipfile.ZipFile(home / "Documents" / "Trips.zip") as zf:
        assert zf.namelist() == ["Trips/goa_tax_receipt.jpg"]


def test_missing_file(home):
    with pytest.raises(files.FileAccessError, match="doesn't exist"):
        files.resolve("Documents/nothing.pdf")


def test_empty_path(home):
    with pytest.raises(files.FileAccessError, match="no path"):
        files.resolve("  ")


# --- find / list ---------------------------------------------------------------------------


def test_find_by_words_newest_first(home):
    old = home / "Documents" / "Tax Invoice 2026.pdf"
    past = time.time() - 3600
    os.utime(old, (past, past))
    out = files.find_files("tax")
    lines = out.splitlines()
    assert "goa_tax_receipt.jpg" in lines[0]
    assert "Tax Invoice 2026.pdf" in lines[1]
    assert "secret" not in out and "node_modules" not in out


def test_find_pattern_in_one_folder(home):
    out = files.find_files("*.pdf", folder="Downloads")
    assert "bill.pdf" in out and "Invoice" not in out


def test_find_nothing(home):
    assert files.find_files("passport").startswith("No files matching 'passport'")


def test_find_refuses_outside_folder(home):
    with pytest.raises(files.FileAccessError):
        files.find_files("private", folder=str(home / "outside"))


def test_list_folder(home):
    out = files.list_folder("Documents")
    lines = out.splitlines()[1:]
    kinds = ["(folder" in line for line in lines]
    assert kinds == sorted(kinds, reverse=True)  # folders first
    assert any("Trips (folder" in line for line in lines)
    assert any("notes.txt (5 B" in line for line in lines)
    assert ".hidden" not in out


# --- open ------------------------------------------------------------------------------------


def test_open_document(home):
    assert files.open_file("Downloads/bill.pdf") == "Opened bill.pdf."
    assert files._opened == [(home / "Downloads" / "bill.pdf").resolve()]


def test_open_folder(home):
    files.open_file("Documents/Trips")
    assert files._opened[0].name == "Trips"


def test_programs_are_never_opened(home):
    with pytest.raises(files.FileAccessError, match="program or script"):
        files.open_file("Downloads/setup.exe")
    assert files._opened == []


def test_open_outside_refused(home):
    with pytest.raises(files.FileAccessError):
        files.open_file(str(home / "outside" / "private.txt"))
    assert files._opened == []


# --- move / make_folder ---------------------------------------------------------------------


def test_move_into_folder(home):
    out = files.move_file("Downloads/bill.pdf", "Documents/Trips")
    assert (home / "Documents" / "Trips" / "bill.pdf").exists()
    assert not (home / "Downloads" / "bill.pdf").exists()
    assert "Moved bill.pdf" in out


def test_rename(home):
    files.move_file("Documents/notes.txt", "Documents/todo.txt")
    assert (home / "Documents" / "todo.txt").read_text() == "notes"


def test_move_never_overwrites(home):
    (home / "Documents" / "bill.pdf").write_text("other")
    with pytest.raises(files.FileAccessError, match="already exists"):
        files.move_file("Downloads/bill.pdf", "Documents")
    assert (home / "Documents" / "bill.pdf").read_text() == "other"


def test_move_outside_refused(home):
    with pytest.raises(files.FileAccessError, match="outside"):
        files.move_file("Downloads/bill.pdf", str(home / "outside"))
    assert (home / "Downloads" / "bill.pdf").exists()


def test_move_allowed_root_refused(home):
    with pytest.raises(files.FileAccessError, match="stays put"):
        files.move_file("Downloads", "Documents")


def test_move_folder_into_itself_refused(home):
    with pytest.raises(files.FileAccessError, match="into itself"):
        files.move_file("Documents/Trips", "Documents/Trips/inner")


def test_move_to_missing_folder(home):
    with pytest.raises(files.FileAccessError, match="make_folder"):
        files.move_file("Downloads/bill.pdf", "Documents/Taxes/bill.pdf")


def test_make_folder(home):
    assert files.make_folder("Documents/Taxes/2026").startswith("Created")
    assert (home / "Documents" / "Taxes" / "2026").is_dir()
    assert "already exists" in files.make_folder("Documents/Taxes")


def test_make_folder_outside_refused(home):
    with pytest.raises(files.FileAccessError):
        files.make_folder(str(home / "outside" / "new"))


# --- zip --------------------------------------------------------------------------------------


def test_zip_files_and_folders(home):
    out = files.zip_files(["Documents/notes.txt", "Documents/Trips"], zip_name="pack")
    z = home / "Documents" / "pack.zip"
    assert "Zipped 2 files" in out and z.exists()
    with zipfile.ZipFile(z) as zf:
        assert sorted(zf.namelist()) == ["Trips/goa_tax_receipt.jpg", "notes.txt"]


def test_zip_never_overwrites(home):
    files.zip_files(["Documents/notes.txt"])
    files.zip_files(["Documents/notes.txt"])
    assert (home / "Documents" / "notes.zip").exists()
    assert (home / "Documents" / "notes (2).zip").exists()


def test_zip_outside_refused(home):
    with pytest.raises(files.FileAccessError):
        files.zip_files([str(home / "outside" / "private.txt")])
    assert not (home / "outside" / "private.zip").exists()


def test_errors_reach_the_model_as_text(home):
    from lyra.brain.agent import run_tool

    async def deny(spec, args):
        return False

    result = asyncio.run(run_tool(REGISTRY, "open_file", {"path": "Downloads/setup.exe"}, deny))
    assert result.get("is_error") and "program or script" in result["content"][0]["text"]


# --- Windows known folders ------------------------------------------------------------------


def test_expand_user_path_follows_known_folders():
    assert expand_user_path("~/Downloads/x.pdf") == known_folder("downloads") / "x.pdf"
    assert expand_user_path("~/other") == Path.home() / "other"


def test_safety_config_resolves_known_folders():
    cfg = SafetyConfig(allowed_folders=["~/Desktop"])
    assert cfg.resolved_folders() == [known_folder("desktop").resolve()]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows known folders")
def test_known_folders_exist():
    for name in ("desktop", "documents", "downloads"):
        assert known_folder(name).is_dir(), name
