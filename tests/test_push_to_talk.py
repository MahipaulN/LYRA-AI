import asyncio
import json
import threading
import time

import numpy as np
import pytest

from lyra import main as entry
from lyra.config import Config, UiConfig
from lyra.ui.hotkeys import HotkeyError, Hotkeys, validate
from lyra.ui.status import RecordingUi, Status
from lyra.voice.latency import LatencyLog, TurnTiming, summarize
from lyra.voice.loop import Command, TerminalInput, VoiceAssistant
from lyra.voice.tts import chime_audio
from lyra.voice.wake_listener import Wake
from tests.test_voice_loop import FakeBrain, FakeSpeaker, QuietConsole, heard, run_events
from tests.test_wake_listener import SIL, blocks, listener

# --- push-to-talk -------------------------------------------------------------------------


def test_hotkey_press_wakes_the_ear_without_the_wake_word():
    ear = listener()
    ptt = threading.Event()
    stream = blocks((SIL, 10), (SIL, 100))

    def pressing():
        for i, b in enumerate(stream):
            if i == 5:
                ptt.set()
            yield b

    wake = ear.wait_for_wake(pressing(), push_to_talk=ptt)
    assert wake.push_to_talk
    assert wake.request == ""
    assert not ptt.is_set()  # consumed


def test_hotkey_during_another_recording_wins():
    """Pressed while the ear records a (false) trigger: that recording is dropped."""
    from tests.test_wake_listener import FIRE, SPEECH

    ear = listener("should not be transcribed")
    ptt = threading.Event()
    stream = blocks((SIL, 20), (SPEECH, 5), (FIRE, 1), (SPEECH, 200))

    def pressing():
        for i, b in enumerate(stream):
            if i == 40:  # mid-utterance
                ptt.set()
            yield b

    wake = ear.wait_for_wake(pressing(), push_to_talk=ptt)
    assert wake.push_to_talk
    assert ear.stt.texts == ["should not be transcribed"]  # Whisper never ran


def ptt_wake() -> Wake:
    return Wake(1.0, "", "", time.perf_counter(), 0.0, push_to_talk=True)


def make(tmp_path, brain=None, speaker=None):
    chimes = []
    a = VoiceAssistant(
        brain or FakeBrain(["Done."]),
        speaker or FakeSpeaker(0.05),
        Config(),
        QuietConsole(),
        ui=RecordingUi(),
        chime=lambda: chimes.append(1),
        latency=LatencyLog(tmp_path / "latency.jsonl"),
    )
    return a, chimes


def test_push_to_talk_chimes_instead_of_yes_boss(tmp_path):
    from lyra.voice.loop import Woke

    a, chimes = make(tmp_path)
    asyncio.run(run_events(a, [Woke(ptt_wake()), 0.05, heard("open notepad"), 0.2]))
    assert chimes == [1]
    assert "Yes, Boss?" not in a.spoken
    assert a.prompt_done.is_set()
    assert Status.LISTENING in a.ui.statuses
    assert a.brain.asked == ["open notepad"]
    row = LatencyLog(tmp_path / "latency.jsonl").read()[-1]
    assert row["source"] == "push_to_talk"


def test_push_to_talk_interrupts_her(tmp_path):
    from lyra.voice.loop import Woke
    from tests.test_voice_loop import wake

    brain = FakeBrain(["A long answer."], delay=0.01)
    a, _ = make(tmp_path, brain, FakeSpeaker(1.0))
    asyncio.run(run_events(a, [wake("talk"), 0.15, Woke(ptt_wake()), 0.1]))
    assert brain.interrupts == 1
    assert a.speaker.cut == ["A long answer."]


def test_hotkeys_validate():
    assert validate("<ctrl>+<alt>+<space>") == "<ctrl>+<alt>+<space>"
    with pytest.raises(HotkeyError):
        Hotkeys({"<ctrl>+<nonsense>": lambda: None})
    defaults = UiConfig()
    validate(defaults.push_to_talk)
    validate(defaults.stop_hotkey)


def test_chime_is_short_and_audible():
    audio = chime_audio()
    assert 0.1 < audio.size / 22050 < 0.3
    assert np.abs(audio).max() > 3000


# --- typed fallback --------------------------------------------------------------------------


def test_typed_request_runs_a_turn(tmp_path):
    a, _ = make(tmp_path, FakeBrain(["Notepad is open."]))
    asyncio.run(run_events(a, [Command("type", "open notepad"), 0.2]))
    assert a.brain.asked == ["open notepad"]
    assert a.spoken == ["Notepad is open."]
    assert LatencyLog(tmp_path / "latency.jsonl").read()[-1]["source"] == "typed"


def test_typed_stop_cancels(tmp_path):
    brain = FakeBrain(["One.", "Two."], delay=0.05)
    a, _ = make(tmp_path, brain, FakeSpeaker(1.0))
    asyncio.run(run_events(a, [Command("type", "count"), 0.2, Command("type", "stop"), 0.2]))
    assert brain.asked == ["count"]
    assert brain.interrupts == 1


def test_terminal_line_answers_a_pending_confirmation_first():
    posted = []

    async def go():
        term = TerminalInput(posted.append, asyncio.get_running_loop())
        asking = asyncio.create_task(term.ask(QuietConsole(), "Go ahead?"))
        await asyncio.sleep(0)
        term.handle("yes")  # answers the question, not a new request
        term.handle("open notepad")  # no question pending: a typed request
        return await asking

    assert asyncio.run(go()) == "yes"
    assert posted == [Command("type", "open notepad")]


def test_terminal_confirm_uses_is_yes():
    async def go(answer):
        term = TerminalInput(lambda e: None, asyncio.get_running_loop())
        confirm = term.confirm_fn(QuietConsole())

        class Spec:
            name = "power"

        task = asyncio.create_task(confirm(Spec(), {"action": "restart"}))
        await asyncio.sleep(0)
        term.handle(answer)
        return await task

    assert asyncio.run(go("yes")) is True
    assert asyncio.run(go("no")) is False


# --- latency log ---------------------------------------------------------------------------


def test_turn_timings_are_logged(tmp_path):
    a, _ = make(tmp_path, FakeBrain(["One.", "Two."]))
    from tests.test_voice_loop import wake

    asyncio.run(run_events(a, [wake("count"), 0.3]))
    row = LatencyLog(tmp_path / "latency.jsonl").read()[-1]
    assert row["source"] == "wake"
    assert row["request"] == "count"
    assert 0 <= row["first_reply_s"] <= row["total_s"]


def test_first_audio_time_comes_from_the_speaker(tmp_path):
    class Timed(FakeSpeaker):
        def speak(self, text, epoch=None):
            self.last_audio_start = time.perf_counter()
            return super().speak(text, epoch)

    a, _ = make(tmp_path, FakeBrain(["Hi."]), Timed(0.01))
    from tests.test_voice_loop import wake

    asyncio.run(run_events(a, [wake("hello"), 0.2]))
    row = LatencyLog(tmp_path / "latency.jsonl").read()[-1]
    assert row["first_reply_s"] <= row["first_audio_s"] <= row["total_s"]


def test_latency_log_off_writes_nothing(tmp_path):
    log = LatencyLog(None)
    log.write(TurnTiming("typed", "x", 0.0))
    assert log.read() == []


def test_summary_median_and_p90():
    rows = [{"stt_s": v, "first_reply_s": v * 2} for v in (0.1, 0.2, 0.3, 0.4, 1.0)]
    out = summarize(rows)
    assert out["stt_s"]["median"] == 0.3
    assert out["stt_s"]["p90"] == 1.0
    assert out["first_reply_s"]["n"] == 5
    assert "first_audio_s" not in out


def test_latency_command(tmp_path, monkeypatch, capsys):
    path = tmp_path / "l.jsonl"
    path.write_text(json.dumps({"stt_s": 0.5, "first_reply_s": 1.5}) + "\n", encoding="utf-8")
    monkeypatch.setattr("lyra.config.UiConfig.model_fields", UiConfig.model_fields)
    monkeypatch.setattr(entry, "load_config", lambda: Config(ui=UiConfig(latency_log=str(path))))
    entry.main(["latency"])
    out = capsys.readouterr().out
    assert "first reply" in out
    assert "1.50" in out
