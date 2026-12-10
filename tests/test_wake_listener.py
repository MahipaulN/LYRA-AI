import threading
from dataclasses import dataclass

import numpy as np

from lyra.config import VoiceConfig
from lyra.voice.vad import CHUNK, EndReason
from lyra.voice.wake_listener import WakeListener

# Blocks are tagged by their constant value:
#   0.0 silence, 0.5 speech, 0.9 the detector fires on this block (also speech)
SIL, SPEECH, FIRE = 0.0, 0.5, 0.9


def blocks(*parts: tuple[float, int]):
    for value, count in parts:
        for _ in range(count):
            yield np.full(CHUNK, value, dtype=np.float32)


class FakeDetector:
    def __init__(self):
        self.last_score = 0.0
        self.resets = 0

    def feed(self, block):
        fired = bool(block[0] == FIRE)
        self.last_score = 0.8 if fired else 0.1
        return fired

    def reset(self):
        self.resets += 1


class FakeVad:
    def __call__(self, block):
        return 0.9 if block[0] > 0 else 0.0

    def reset(self):
        pass


@dataclass
class Result:
    text: str


class FakeStt:
    def __init__(self, *texts):
        self.texts = list(texts)
        self.heard_seconds: list[float] = []
        self.prompts: list[str | None] = []

    def transcribe(self, audio, prompt=None):
        self.heard_seconds.append(audio.size / 16000)
        self.prompts.append(prompt)
        return Result(self.texts.pop(0))


def listener(*texts) -> WakeListener:
    return WakeListener(FakeDetector(), FakeVad(), FakeStt(*texts), VoiceConfig(end_silence_ms=320))


# 10 blocks = 320 ms
def test_one_breath_request():
    ear = listener("Lyra, open notepad.")
    triggered = []
    wake = ear.wait_for_wake(
        blocks((SIL, 30), (SPEECH, 10), (FIRE, 1), (SPEECH, 30), (SIL, 20)),
        on_trigger=lambda: triggered.append(1),
    )
    assert wake.request == "open notepad."
    assert wake.score == 0.8
    assert triggered == [1]
    # Whisper got the speech from before the trigger ("Lyra") too, not just after it.
    assert ear.stt.heard_seconds[0] > 40 * CHUNK / 16000


def test_bare_wake_has_no_request():
    wake = listener("Lyra.").wait_for_wake(blocks((SIL, 30), (SPEECH, 10), (FIRE, 1), (SIL, 20)))
    assert wake.heard == "Lyra."
    assert wake.request == ""


def test_whisper_rejects_false_trigger_and_keeps_listening():
    ear = listener("Laura, come here.", "Lyra, stop.")
    wake = ear.wait_for_wake(
        blocks(
            (SIL, 30), (SPEECH, 10), (FIRE, 1), (SIL, 20),
            (SIL, 30), (SPEECH, 10), (FIRE, 1), (SIL, 20),
        )
    )
    assert wake.request == "stop."
    assert ear.rejected == 1
    assert ear.rejected_texts == ["Laura, come here."]
    assert ear.stt.prompts == ["Lyra.", "Lyra."]  # wake checks prime Whisper with the name


def test_stream_end_returns_none():
    assert listener().wait_for_wake(blocks((SIL, 50))) is None


def test_stop_event_ends_wait():
    stop = threading.Event()
    stop.set()
    assert listener().wait_for_wake(blocks((SIL, 50)), stop=stop) is None


def test_listen_request():
    ear = listener("Open notepad.")
    heard = ear.listen_request(blocks((SIL, 10), (SPEECH, 20), (SIL, 20)))
    assert heard.text == "Open notepad."
    assert heard.reason is EndReason.SILENCE


def test_listen_request_nothing_said():
    ear = WakeListener(
        FakeDetector(), FakeVad(), FakeStt(), VoiceConfig(no_speech_timeout_s=0.5)
    )
    heard = ear.listen_request(blocks((SIL, 100)))
    assert heard.text == ""
    assert heard.reason is EndReason.NO_SPEECH


def test_skip_until_discards_audio():
    ear = listener()
    event = threading.Event()
    stream = blocks((SPEECH, 5), (FIRE, 1), (SIL, 100))
    seen = []

    def counting():
        for i, b in enumerate(stream):
            seen.append(i)
            if i == 20:
                event.set()
            yield b

    gen = counting()
    ear.skip_until(gen, event)
    assert len(seen) == 21  # stopped on the block where the event was set
    assert ear.detector.resets == 1
