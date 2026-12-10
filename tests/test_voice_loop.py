import asyncio
import threading
import time

import numpy as np
import pytest

from lyra import main as entry
from lyra.config import Config
from lyra.voice.loop import (
    EarClosed,
    HeardRequest,
    Rejected,
    Triggered,
    VoiceAssistant,
    Woke,
    ear_loop,
    is_stop_command,
)
from lyra.voice.vad import EndReason
from lyra.voice.wake_listener import Heard, Wake


class FakeSpeaker:
    """Speaking takes ``seconds``; stop() cuts it short like PiperTTS."""

    def __init__(self, seconds: float = 0.0):
        self.seconds = seconds
        self._epoch = 0
        self.finished: list[str] = []
        self.cut: list[str] = []

    @property
    def epoch(self):
        return self._epoch

    def speak(self, text, epoch=None):
        start = self._epoch if epoch is None else epoch
        deadline = time.monotonic() + self.seconds
        while time.monotonic() < deadline:
            if self._epoch != start:
                break
            time.sleep(0.005)
        if self._epoch != start:
            self.cut.append(text)
            return False
        self.finished.append(text)
        return True

    def stop(self):
        self._epoch += 1


class FakeBrain:
    def __init__(self, replies=("Done.",), delay: float = 0.0):
        self.replies = list(replies)
        self.delay = delay
        self.asked: list[str] = []
        self.interrupts = 0
        self._interrupted = asyncio.Event()

    async def ask(self, text):
        self.asked.append(text)
        self._interrupted.clear()
        for reply in self.replies:
            if self.delay:
                try:
                    await asyncio.wait_for(self._interrupted.wait(), self.delay)
                    return  # interrupted: the stream ends
                except TimeoutError:
                    pass
            yield f"{reply}"

    async def interrupt(self):
        self.interrupts += 1
        self._interrupted.set()


class QuietConsole:
    def __init__(self):
        self.printed: list[str] = []

    def print(self, text=""):
        self.printed.append(str(text))


def wake(request: str, heard: str | None = None) -> Woke:
    text = heard or (f"Lyra, {request}" if request else "Lyra.")
    return Woke(Wake(0.9, text, request, time.perf_counter(), 0.2))


def heard(text: str) -> HeardRequest:
    return HeardRequest(Heard(text, EndReason.SILENCE, time.perf_counter(), 0.2))


async def run_events(assistant: VoiceAssistant, events, gap: float = 0.0):
    q: asyncio.Queue = asyncio.Queue()

    async def feed():
        for e in events:
            if isinstance(e, float):  # a pause in the script
                await asyncio.sleep(e)
                continue
            q.put_nowait(e)
            await asyncio.sleep(gap)
        q.put_nowait(EarClosed())

    feeder = asyncio.create_task(feed())
    result = await assistant.run(q)
    await feeder
    return result


def make(brain=None, speaker=None):
    return VoiceAssistant(brain or FakeBrain(), speaker or FakeSpeaker(), Config(), QuietConsole())


@pytest.mark.parametrize(
    "text",
    ["stop", "Stop.", "stop!", "Never mind.", "cancel that", "OK, stop.", "be quiet", "Stuck."],
)
def test_stop_commands(text):
    assert is_stop_command(text)


@pytest.mark.parametrize("text", ["stop the music", "open notepad", "", "don't stop"])
def test_not_stop_commands(text):
    assert not is_stop_command(text)


# --- #8: the loop -------------------------------------------------------------------


def test_one_breath_request_is_answered_aloud():
    a = make(FakeBrain(["Notepad is open, Boss."]))
    asyncio.run(run_events(a, [wake("open notepad."), 0.1]))
    assert a.brain.asked == ["open notepad."]
    assert a.speaker.finished == ["Notepad is open, Boss."]
    assert any("latency" in p for p in a.console.printed)


def test_bare_wake_says_yes_boss_then_takes_request():
    a = make(FakeBrain(["Notepad is open, Boss."]))
    asyncio.run(run_events(a, [wake(""), 0.05, heard("Open notepad."), 0.1]))
    assert a.speaker.finished == ["Yes, Boss?", "Notepad is open, Boss."]
    assert a.brain.asked == ["Open notepad."]
    assert a.prompt_done.is_set()  # the ear was told it may record now


def test_nothing_heard_after_wake_is_ignored():
    a = make()
    asyncio.run(run_events(a, [wake(""), 0.05, heard(""), 0.05]))
    assert a.brain.asked == []


def test_ear_error_is_returned():
    a = make()

    async def go():
        q: asyncio.Queue = asyncio.Queue()
        q.put_nowait(EarClosed("mic unplugged"))
        return await a.run(q)

    assert asyncio.run(go()) == "mic unplugged"


def test_turn_errors_dont_kill_the_loop():
    class Broken(FakeBrain):
        async def ask(self, text):
            self.asked.append(text)
            raise RuntimeError("model down")
            yield  # pragma: no cover

    a = make(Broken())
    asyncio.run(run_events(a, [wake("one"), 0.05, wake("two"), 0.05]))
    assert a.brain.asked == ["one", "two"]
    assert sum("turn failed" in p for p in a.console.printed) == 2


# --- #9: barge-in ----------------------------------------------------------------------


def test_lyra_stop_cuts_speech_and_cancels_the_task():
    brain = FakeBrain(["First sentence.", "Second.", "Third."], delay=0.05)
    speaker = FakeSpeaker(seconds=1.0)
    a = make(brain, speaker)
    asyncio.run(
        run_events(a, [wake("tell me a story"), 0.2, Triggered(), wake("stop."), 0.3])
    )
    assert speaker.cut == ["First sentence."]  # cut mid-sentence
    assert speaker.finished == []
    assert brain.interrupts == 1
    assert "Second." not in a.spoken  # the task was cancelled, nothing more was said
    assert a.requests == ["tell me a story"]


def test_barge_in_with_a_new_request_replaces_the_old_one():
    brain = FakeBrain(["Okay."], delay=0.05)
    speaker = FakeSpeaker(seconds=0.5)
    a = make(brain, speaker)
    asyncio.run(
        run_events(a, [wake("tell me a story"), 0.15, Triggered(), wake("open notepad"), 0.8])
    )
    assert brain.asked == ["tell me a story", "open notepad"]
    assert brain.interrupts == 1
    assert speaker.cut == ["Okay."]
    assert speaker.finished == ["Okay."]  # the new request's reply


def test_trigger_cuts_speech_immediately():
    speaker = FakeSpeaker(seconds=2.0)
    a = make(FakeBrain(["A long reply."]), speaker)
    started = time.perf_counter()
    asyncio.run(run_events(a, [wake("talk"), 0.1, Triggered(), 0.05]))
    assert speaker.cut == ["A long reply."]
    assert time.perf_counter() - started < 1.5


def test_bare_lyra_while_talking_interrupts_and_asks():
    brain = FakeBrain(["Long answer."], delay=0.01)
    speaker = FakeSpeaker(seconds=1.0)
    a = make(brain, speaker)
    asyncio.run(run_events(a, [wake("talk"), 0.1, Triggered(), wake(""), 0.1]))
    assert brain.interrupts == 1
    assert "Yes, Boss?" in a.spoken


def test_false_trigger_repeats_the_cut_sentence():
    speaker = FakeSpeaker(seconds=0.4)
    a = make(FakeBrain(["Here is your answer.", "And more."]), speaker)
    asyncio.run(run_events(a, [wake("question"), 0.1, Triggered(), 0.05, Rejected("music"), 1.5]))
    assert speaker.cut == ["Here is your answer."]
    assert speaker.finished == ["Here is your answer.", "And more."]
    assert a.brain.interrupts == 0


def test_stop_while_idle_does_nothing():
    a = make()
    asyncio.run(run_events(a, [Triggered(), wake("stop"), 0.05]))
    assert a.brain.asked == []
    assert a.brain.interrupts == 0


# --- the ear thread -----------------------------------------------------------------


class ScriptedListener:
    def __init__(self, wakes, heards=()):
        self.wakes = list(wakes)
        self.heards = list(heards)
        self.skipped = 0

    def wait_for_wake(self, blocks, on_trigger=None, stop=None, on_reject=None, is_speaking=None):
        if not self.wakes:
            return None
        if on_trigger:
            on_trigger()
        return self.wakes.pop(0)

    def skip_until(self, blocks, event, timeout=10.0):
        self.skipped += 1
        assert event.wait(1.0), "ear should wait for the prompt"

    def listen_request(self, blocks):
        return self.heards.pop(0)


def test_ear_posts_events_in_order_and_waits_for_the_prompt():
    w1 = Wake(0.9, "Lyra, open notepad.", "open notepad.", 0.0, 0.1)
    w2 = Wake(0.9, "Lyra.", "", 0.0, 0.1)
    h = Heard("What time is it?", EndReason.SILENCE, 0.0, 0.1)
    listener = ScriptedListener([w1, w2], [h])
    posted = []
    prompt_done = threading.Event()

    def post(e):
        posted.append(e)
        if isinstance(e, Woke) and not e.wake.request:
            prompt_done.set()  # the brain finished "Yes, Boss?"

    blocks = iter([np.zeros(512)])
    ear_loop(listener, blocks, post, prompt_done, threading.Event())
    kinds = [type(e).__name__ for e in posted]
    assert kinds == ["Triggered", "Woke", "Triggered", "Woke", "HeardRequest", "EarClosed"]
    assert listener.skipped == 1


def test_ear_reports_mic_errors():
    class Boom(ScriptedListener):
        def wait_for_wake(self, *a, **k):
            raise OSError("device unplugged")

    posted = []
    ear_loop(Boom([]), iter([]), posted.append, threading.Event(), threading.Event())
    assert isinstance(posted[-1], EarClosed)
    assert "unplugged" in posted[-1].error


def test_voice_command_without_model_explains(monkeypatch, capsys, tmp_path):
    from lyra.voice import wakeword

    monkeypatch.setattr(wakeword, "DEFAULT_MODEL", tmp_path / "missing.npz")
    entry.main(["voice"])
    assert "wakeword train" in capsys.readouterr().out


def test_speaking_flag_is_set_only_while_talking():
    seen = []

    class Watching(FakeSpeaker):
        def speak(self, text, epoch=None):
            seen.append(a.speaking)
            return super().speak(text, epoch)

    a = make(FakeBrain(["Hi."]), Watching())
    asyncio.run(run_events(a, [wake("hello"), 0.1]))
    assert seen == [True]
    assert a.speaking is False


def test_after_a_real_stop_no_further_sentence_starts():
    """Streamed sentences queued behind the cut one must not be spoken, even briefly."""

    class SlowStop(FakeBrain):
        async def interrupt(self):
            await asyncio.sleep(0.3)  # the SDK takes a moment to stop the stream
            await super().interrupt()

    brain = SlowStop(["One.", "Two.", "Three."])  # all available at once, like a stream
    speaker = FakeSpeaker(seconds=0.5)
    a = make(brain, speaker)
    asyncio.run(run_events(a, [wake("count"), 0.1, Triggered(), wake("stop"), 1.0]))
    assert a.spoken == ["One."]
    assert speaker.cut == ["One."]
