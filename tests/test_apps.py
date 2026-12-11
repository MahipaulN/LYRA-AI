import os
import sys
from pathlib import Path

import pytest

from lyra.brain.registry import REGISTRY, Risk
from lyra.tools import apps


@pytest.fixture
def launched(monkeypatch) -> list[str]:
    calls: list[str] = []
    monkeypatch.setattr(apps, "_launch", calls.append)
    return calls


START_APPS: list[tuple[str, str]] = []  # what the fake Get-StartApps returns


@pytest.fixture(autouse=True)
def _fresh_cache(monkeypatch):
    """No real Start-menu scans in tests; each test sets START_APPS if it needs some."""
    apps.clear_shortcut_cache()
    START_APPS.clear()
    monkeypatch.setattr(apps, "_scan_start_apps", lambda: list(START_APPS))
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



# --- Start apps (Store apps included) --------------------------------------------------


def add_start_apps(*rows):
    START_APPS.extend((apps._normalize(n), app_id) for n, app_id in rows)


def test_store_app_opens_through_apps_folder(launched):
    add_start_apps(("WhatsApp", "5319275A.WhatsAppDesktop_cv1g1gvanyjgm!App"))
    apps.open_app("WhatsApp")
    assert launched == ["shell:AppsFolder\\5319275A.WhatsAppDesktop_cv1g1gvanyjgm!App"]


def test_alias_reaches_start_menu_name(launched):
    add_start_apps(("Visual Studio Code", "Microsoft.VisualStudioCode"), ("Google Chrome", "Chrome"))
    apps.open_app("VS Code")
    apps.open_app("chrome")
    assert launched == ["shell:AppsFolder\\Microsoft.VisualStudioCode", "shell:AppsFolder\\Chrome"]


def test_not_installed_says_so(launched, start_menu):
    with pytest.raises(apps.AppNotFoundError, match="isn't installed"):
        apps.open_app("vs code")
    assert launched == []


def test_system_apps_skip_the_scan(launched):
    add_start_apps(("Notepad++", "x"))
    apps.open_app("notepad")
    assert launched == ["notepad.exe"]


def test_match_prefers_exact_then_shortest():
    entries = [("pycharm 2025.1.3.1", "pc"), ("calculator", "calc"), ("graphing calculator", "g")]
    assert apps._match("calculator", entries) == "calc"
    assert apps._match("pycharm", entries) == "pc"
    assert apps._match("lator", entries) is None  # inside a word doesn't count


def test_launch_uses_explorer_for_app_ids(monkeypatch):
    started = []
    monkeypatch.setattr(apps.subprocess, "Popen", lambda args, **kw: started.append(args))
    apps._launch("shell:AppsFolder\\Chrome")
    assert started == [["explorer.exe", "shell:AppsFolder\\Chrome"]]


# --- focus / close -----------------------------------------------------------------------

W = apps.AppWindow


@pytest.fixture
def desktop(monkeypatch):
    windows = [
        W(1, "notes.txt - Notepad", "notepad"),
        W(2, "Notepad tips - Google Chrome", "chrome"),
        W(3, "Inbox - Google Chrome", "chrome", minimized=True),
        W(4, "Calculator", "applicationframehost"),
        W(5, "Project LYRA - Visual Studio Code", "code"),
    ]
    monkeypatch.setattr(apps, "list_windows", lambda: list(windows))
    acted = []
    monkeypatch.setattr(apps, "_focus", lambda w: acted.append(("focus", w.handle)))
    monkeypatch.setattr(apps, "_close", lambda w: acted.append(("close", w.handle)))
    return acted


def test_windows_match_by_process_not_title(desktop):
    assert [w.handle for w in apps.find_windows("notepad")] == [1]  # not the Chrome tab
    assert [w.handle for w in apps.find_windows("chrome")] == [2, 3]
    assert [w.handle for w in apps.find_windows("vs code")] == [5]


def test_store_app_windows_match_by_title(desktop):
    assert [w.handle for w in apps.find_windows("calculator")] == [4]


def test_focus_app(desktop):
    assert apps.focus_app("vs code") == "Switched to vs code."
    assert desktop == [("focus", 5)]


def test_focus_app_not_open(desktop):
    assert apps.focus_app("paint") == "paint isn't open."
    assert desktop == []


def test_close_app_closes_every_window(desktop):
    assert apps.close_app("chrome") == "Closed chrome (2 windows)."
    assert desktop == [("close", 2), ("close", 3)]


def test_close_app_not_open(desktop):
    assert apps.close_app("spotify") == "spotify isn't open."


def test_list_open_apps(desktop):
    out = apps.list_open_apps()
    assert "chrome: 2 window(s)" in out
    assert "notepad: 1 window(s)" in out


def test_tools_are_registered_safe():
    for name in ("open_app", "focus_app", "close_app", "list_open_apps"):
        assert REGISTRY.get(name).risk is Risk.SAFE


@pytest.mark.skipif(sys.platform != "win32", reason="Win32 window APIs")
def test_process_name_of_this_process():
    assert apps._process_name(os.getpid()) == Path(sys.executable).stem.lower()


@pytest.mark.skipif(sys.platform != "win32", reason="Win32 window APIs")
def test_list_windows_is_fast_and_well_formed():
    import time

    apps.list_windows()  # warm ctypes
    t0 = time.perf_counter()
    windows = apps.list_windows()
    assert time.perf_counter() - t0 < 0.3
    for w in windows:
        assert w.title and w.process and w.handle
