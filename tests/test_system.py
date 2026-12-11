import asyncio
import sys
from types import SimpleNamespace

import psutil
import pytest

from lyra.brain.registry import REGISTRY, Risk
from lyra.tools import system


class FakeAudio:
    def __init__(self, level=50, muted=False):
        self.level, self.muted = level, muted

    def get(self):
        return self.level, self.muted

    def set(self, level):
        self.level = level
        if level > 0:
            self.muted = False

    def mute(self, muted):
        self.muted = muted


@pytest.fixture
def audio(monkeypatch) -> FakeAudio:
    fake = FakeAudio()
    monkeypatch.setattr(system, "_get_volume", fake.get)
    monkeypatch.setattr(system, "_set_volume", fake.set)
    monkeypatch.setattr(system, "_set_mute", fake.mute)
    return fake


@pytest.fixture
def screen(monkeypatch) -> dict:
    state = {"level": 60}
    monkeypatch.setattr(system, "_get_brightness", lambda: state["level"])
    monkeypatch.setattr(system, "_set_brightness", lambda v: state.update(level=v))
    return state


def test_tools_registered_safe():
    for name in (
        "get_volume",
        "set_volume",
        "change_volume",
        "mute",
        "get_brightness",
        "set_brightness",
        "change_brightness",
        "lock_pc",
        "battery_status",
        "take_screenshot",
    ):
        assert REGISTRY.get(name).risk is Risk.SAFE, name


def test_set_volume(audio):
    assert system.set_volume(40) == "Volume set to 40%."
    assert audio.level == 40


def test_volume_is_clamped(audio):
    system.set_volume(150)
    assert audio.level == 100
    system.set_volume(-5)
    assert audio.level == 0


def test_change_volume(audio):
    assert system.change_volume(10) == "Volume up to 60%."
    assert system.change_volume(-80) == "Volume down to 0%."


def test_mute_and_report(audio):
    assert system.mute() == "Muted."
    assert system.get_volume() == "Volume is 50% (muted)."
    assert system.mute(False) == "Unmuted."
    assert system.get_volume() == "Volume is 50%."


def test_brightness(screen):
    assert system.set_brightness(30) == "Brightness set to 30%."
    assert system.change_brightness(-40) == "Brightness down to 0%."
    assert system.change_brightness(25) == "Brightness up to 25%."
    assert system.get_brightness() == "Brightness is 25%."


def test_brightness_unavailable_is_a_clear_error(monkeypatch):
    import screen_brightness_control as sbc

    def boom(*a, **k):
        raise RuntimeError("no WMI monitor")

    monkeypatch.setattr(sbc, "get_brightness", boom)
    with pytest.raises(system.BrightnessUnavailableError, match="can't be read"):
        system.get_brightness()


def test_lock(monkeypatch):
    calls = []
    monkeypatch.setattr(system, "_lock_workstation", lambda: calls.append(1) or True)
    assert system.lock_pc() == "Locked."
    assert calls == [1]


def test_lock_refused(monkeypatch):
    monkeypatch.setattr(system, "_lock_workstation", lambda: False)
    with pytest.raises(OSError):
        system.lock_pc()


def battery(percent, plugged, secs):
    return SimpleNamespace(percent=percent, power_plugged=plugged, secsleft=secs)


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        (None, "This PC has no battery."),
        (battery(100, True, psutil.POWER_TIME_UNLIMITED), "Battery 100%, plugged in, full."),
        (battery(63.4, True, psutil.POWER_TIME_UNLIMITED), "Battery 63%, plugged in, charging."),
        (battery(41, False, 5400), "Battery 41%, on battery, about 1 h 30 min left."),
        (battery(12, False, 1200), "Battery 12%, on battery, about 20 min left."),
        (battery(80, False, psutil.POWER_TIME_UNKNOWN), "Battery 80%, on battery."),
    ],
)
def test_battery(monkeypatch, state, expected):
    monkeypatch.setattr(system, "_battery", lambda: state)
    assert system.battery_status() == expected


def test_screenshot_saves_png(monkeypatch, tmp_path):
    grabbed = []
    monkeypatch.setattr(system, "screenshot_dir", lambda: tmp_path / "Screenshots")
    monkeypatch.setattr(system, "_grab", lambda p: grabbed.append(p) or p.write_bytes(b"png"))
    reply = system.take_screenshot()
    assert len(grabbed) == 1
    path = grabbed[0]
    assert path.parent == tmp_path / "Screenshots" and path.suffix == ".png"
    assert path.name in reply


def test_tools_run_through_registry_in_a_thread(audio):
    out = asyncio.run(REGISTRY.call("set_volume", {"level": 25}))
    assert out == "Volume set to 25%." and audio.level == 25


@pytest.mark.skipif(sys.platform != "win32", reason="Windows known folders")
def test_pictures_dir_exists():
    assert system.pictures_dir().is_dir()
