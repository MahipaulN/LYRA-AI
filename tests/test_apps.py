from pathlib import Path

import pytest

from lyra.brain.registry import REGISTRY, Risk
from lyra.tools import apps


@pytest.fixture
def launched(monkeypatch) -> list[str]:
    calls: list[str] = []
    monkeypatch.setattr(apps, "_launch", calls.append)
    return calls


@pytest.fixture(autouse=True)
def _fresh_cache():
    apps.clear_shortcut_cache()
    yield
    apps.clear_shortcut_cache()


@pytest.fixture
def start_menu(tmp_path: Path, monkeypatch) -> Path:
    progs = tmp_path / "Programs"
    (progs / "Spotify Inc").mkdir(parents=True)
    (progs / "Spotify Inc" / "Spotify.lnk").write_text("")
    (progs / "Discord Inc").mkdir()
    (progs / "Discord Inc" / "Discord.lnk").write_text("")
    (progs / "Discord Inc" / "Discord Updater.lnk").write_text("")
    (progs / "readme.txt").write_text("")
    monkeypatch.setattr(apps, "_start_menu_dirs", lambda: [progs])
    monkeypatch.setattr(apps.shutil, "which", lambda _: None)
    return progs


def test_open_app_is_registered_safe():
    spec = REGISTRY.get("open_app")
    assert spec.risk is Risk.SAFE
    assert spec.input_schema["required"] == ["name"]


def test_known_app_uses_map(launched):
    assert apps.open_app("Notepad") == "Opened Notepad."
    assert launched == ["notepad.exe"]


def test_filler_words_ignored(launched):
    apps.open_app("the calculator app")
    assert launched == ["calc.exe"]


def test_start_menu_shortcut(launched, start_menu):
    apps.open_app("discord")
    assert launched == [str(start_menu / "Discord Inc" / "Discord.lnk")]


def test_shortcut_prefix_prefers_shortest(start_menu):
    assert apps.find_shortcut("disc").name == "Discord.lnk"


def test_non_shortcuts_ignored(start_menu):
    assert apps.find_shortcut("readme") is None


def test_unknown_app_raises(launched, start_menu):
    with pytest.raises(apps.AppNotFoundError):
        apps.open_app("teleporter")
    assert launched == []


def test_empty_name_raises(launched):
    with pytest.raises(apps.AppNotFoundError):
        apps.open_app("  !! ")


def test_path_executables_not_launched(launched, start_menu, monkeypatch):
    """Something on PATH but not in the map or Start menu must not open."""
    monkeypatch.setattr(apps.shutil, "which", lambda name: f"C:/Windows/{name}.exe")
    with pytest.raises(apps.AppNotFoundError):
        apps.open_app("shutdown")
    assert launched == []


def test_shortcut_scan_is_cached(start_menu, monkeypatch):
    scans: list[int] = []
    real = apps._scan_shortcuts
    monkeypatch.setattr(apps, "_scan_shortcuts", lambda d: scans.append(1) or real(d))
    apps.find_shortcut("spotify")
    apps.find_shortcut("discord")
    assert len(scans) == 1


def test_shortcut_cache_refreshes_on_miss(start_menu):
    assert apps.find_shortcut("obs") is None
    (start_menu / "OBS Studio.lnk").write_text("")
    assert apps.find_shortcut("obs").name == "OBS Studio.lnk"
