import asyncio
import os

import pytest

from lyra.config import Config
from lyra.ui.status import STATUS_COLOR, MultiUi, RecordingUi, Status
from lyra.ui.tray import status_icon
from lyra.voice.loop import Command, VoiceAssistant

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # no real windows in tests


# --- tray icon ------------------------------------------------------------------------


@pytest.mark.parametrize("status", list(Status))
def test_status_icon_uses_status_colour(status):
    img = status_icon(status)
    assert img.size == (64, 64)
    # a pixel inside the coloured ring, outside the white centre
    assert img.getpixel((14, 32))[:3] == STATUS_COLOR[status]


def test_multi_ui_fans_out():
    a, b = RecordingUi(), RecordingUi()
    ui = MultiUi(a, b)
    ui.set_status(Status.THINKING)
    ui.add_line("you", "hi")
    assert a.statuses == b.statuses == [Status.THINKING]
    assert a.lines == b.lines == [("you", "hi")]


# --- the voice loop drives the UI --------------------------------------------------------

from tests.test_voice_loop import FakeBrain, FakeSpeaker, QuietConsole, heard, run_events, wake


def assistant(ui, brain=None):
    return VoiceAssistant(brain or FakeBrain(["Notepad is open."]), FakeSpeaker(0.05), Config(), QuietConsole(), ui=ui)


def test_turn_walks_through_the_states():
    ui = RecordingUi()
    asyncio.run(run_events(assistant(ui), [wake("open notepad"), 0.2]))
    assert ui.statuses == [
        Status.IDLE, Status.THINKING, Status.SPEAKING, Status.THINKING, Status.IDLE,
    ]
    assert ui.lines == [("you", "open notepad"), ("lyra", "Notepad is open.")]


def test_bare_wake_shows_listening():
    ui = RecordingUi()
    asyncio.run(run_events(assistant(ui), [wake(""), 0.1]))
    assert Status.LISTENING in ui.statuses


def test_nothing_heard_goes_back_to_idle():
    ui = RecordingUi()
    asyncio.run(run_events(assistant(ui), [wake(""), 0.05, heard(""), 0.05]))
    assert ui.statuses[-1] is Status.IDLE


def test_pause_command_shows_paused_and_ear_sees_it():
    ui = RecordingUi()
    a = assistant(ui)
    asyncio.run(run_events(a, [Command("pause", True), 0.05]))
    assert a.paused is True
    assert ui.statuses[-1] is Status.PAUSED


def test_stop_command_cancels_the_turn():
    brain = FakeBrain(["One.", "Two."], delay=0.05)
    a = VoiceAssistant(brain, FakeSpeaker(1.0), Config(), QuietConsole(), ui=RecordingUi())
    asyncio.run(run_events(a, [wake("count"), 0.2, Command("stop"), 0.3]))
    assert brain.interrupts == 1
    assert a.speaker.cut == ["One."]


def test_quit_command_ends_the_loop():
    a = assistant(RecordingUi())

    async def go():
        q: asyncio.Queue = asyncio.Queue()
        q.put_nowait(Command("quit"))
        return await a.run(q)

    assert asyncio.run(go()) is None


# --- overlay (offscreen Qt) ------------------------------------------------------------


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_overlay_shows_transcript_and_status(qapp):
    from lyra.ui.overlay import MAX_LINES, Overlay, QtUi

    overlay = Overlay("Lyra")
    ui = QtUi()
    overlay.connect(ui)
    ui.set_status(Status.LISTENING)
    for i in range(MAX_LINES + 2):
        ui.add_line("you", f"line {i}")
    qapp.processEvents()
    assert overlay.isVisible()
    assert "Listening" in overlay.title.text()
    assert "line 0" not in overlay.body.text()  # only the last few lines are kept
    assert f"line {MAX_LINES + 1}" in overlay.body.text()


def test_overlay_escapes_html_and_respects_disable(qapp):
    from lyra.ui.overlay import Overlay

    overlay = Overlay()
    overlay.on_line("lyra", "<b>bold</b> & more")
    assert "&lt;b&gt;" in overlay.body.text()
    overlay.set_enabled(False)
    overlay.on_line("you", "hidden")
    assert not overlay.isVisible()


def test_overlay_hides_when_idle(qapp):
    from lyra.ui.overlay import Overlay

    overlay = Overlay()
    overlay.on_status(Status.SPEAKING)
    assert overlay.isVisible()
    overlay.on_status(Status.IDLE)
    assert overlay.hide_timer.isActive()
    overlay._idle_hide()
    assert not overlay.isVisible()
