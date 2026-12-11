import asyncio
import sys
import types
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest

from lyra import chat as chat_mod
from lyra.config import Config, VoiceConfig
from lyra.voice import tts as tts_mod
from lyra.voice.tts import PiperTTS, clean_for_speech, is_silent

RATE = 16000


@dataclass
class FakeChunk:
    audio_int16_array: np.ndarray


@dataclass
class FakeVoice:
    """Stands in for piper's PiperVoice: one tone per sentence."""

    texts: list[str] = field(default_factory=list)

    class config:  # mimics PiperVoice.config
        sample_rate = RATE

    def synthesize(self, text, syn_config=None):
        self.texts.append(text)
        for _ in [s for s in text.split(".") if s.strip()]:
            t = np.arange(RATE // 10) / RATE
            yield FakeChunk((np.sin(2 * np.pi * 440 * t) * 10000).astype(np.int16))


@pytest.fixture
def fake_tts(tmp_path) -> PiperTTS:
    tts = PiperTTS(models_dir=tmp_path)
    tts._voice = FakeVoice()
    return tts


class FakeStream:
    def __init__(self, log, **kwargs):
        self.log = log
        log.append(("open", kwargs))

    def start(self):
        self.log.append(("start",))

    def write(self, data):
        self.log.append(("write", len(data)))

    def stop(self):
        self.log.append(("stop",))

    def abort(self):
        self.log.append(("abort",))

    def close(self):
        self.log.append(("close",))


@pytest.fixture
def fake_sd(monkeypatch) -> list:
    log: list = []
    module = types.SimpleNamespace(OutputStream=lambda **kw: FakeStream(log, **kw))
    monkeypatch.setitem(sys.modules, "sounddevice", module)
    return log


# --- text cleanup -----------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "spoken"),
    [
        ("**Done**, Boss.", "Done, Boss."),
        ("Opened `notepad`.", "Opened notepad."),
        ("See [the docs](https://x.y/z).", "See the docs."),
        ("Go to https://example.com now", "Go to a link now"),
        ("# Title\n- one\n- two\n1. three", "Title one two three"),
        ("Code:\n```python\nprint(1)\n```\nok", "Code: ok"),
        ("   ", ""),
        ("It's 23°C, today 17-30°C.", "It's 23 degrees, today 17 to 30 degrees."),
        ("72 °F and 22 to 31°C", "72 degrees Fahrenheit and 22 to 31 degrees"),
        ("wind 10 km/h", "wind 10 kilometres per hour"),
    ],
)
def test_clean_for_speech(raw, spoken):
    assert clean_for_speech(raw) == spoken


def test_is_silent():
    assert is_silent(np.zeros(100, dtype=np.int16))
    assert is_silent(np.zeros(0, dtype=np.int16))
    assert not is_silent((np.ones(100) * 8000).astype(np.int16))
    assert not is_silent(np.ones(100, dtype=np.float32) * 0.5)


# --- synthesis --------------------------------------------------------------


def test_stream_one_chunk_per_sentence_with_pause(fake_tts):
    chunks = list(fake_tts.stream("One. Two. Three."))
    assert len(chunks) == 3
    pause = int(RATE * tts_mod.SENTENCE_PAUSE)
    assert len(chunks[0]) == RATE // 10
    assert len(chunks[1]) == RATE // 10 + pause
    assert not chunks[1][:pause].any()


def test_markdown_cleaned_before_synthesis(fake_tts):
    list(fake_tts.stream("**Hi** Boss."))
    assert fake_tts.voice.texts == ["Hi Boss."]


def test_empty_text_makes_no_audio(fake_tts):
    assert fake_tts.synthesize("``` ```").size == 0
    assert fake_tts.voice.texts == []


def test_to_wav(fake_tts, tmp_path):
    path = fake_tts.to_wav("Hello there.", tmp_path / "out.wav")
    with wave.open(str(path)) as wav:
        assert wav.getframerate() == RATE
        assert wav.getnchannels() == 1
        audio = np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16)
    assert not is_silent(audio)


def test_speed_from_config():
    assert PiperTTS.from_config(VoiceConfig(tts_speed=1.0)).length_scale is None
    assert PiperTTS.from_config(VoiceConfig(tts_speed=1.25)).length_scale == pytest.approx(0.8)


def test_ensure_model_downloads_when_missing(tmp_path, monkeypatch):
    calls = []

    def fake_download(voice, download_dir):
        calls.append(voice)
        (download_dir / f"{voice}.onnx").write_bytes(b"x")
        (download_dir / f"{voice}.onnx.json").write_text("{}")
        return voice

    import piper_tts.download_voices as dl

    monkeypatch.setattr(dl, "download_voice", fake_download)
    tts = PiperTTS("en_US-test-low", models_dir=tmp_path / "piper")
    assert tts.ensure_model() == tmp_path / "piper" / "en_US-test-low.onnx"
    tts.ensure_model()
    assert calls == ["en_US-test-low"]  # second call finds it on disk


# --- playback ---------------------------------------------------------------


def test_speak_plays_all_audio(fake_tts, fake_sd):
    assert fake_tts.speak("One. Two.") is True
    written = sum(e[1] for e in fake_sd if e[0] == "write")
    assert written == 2 * (RATE // 10) + int(RATE * tts_mod.SENTENCE_PAUSE)
    assert fake_sd[0] == ("open", {"samplerate": RATE, "channels": 1, "dtype": "int16"})
    assert fake_sd[-2:] == [("stop",), ("close",)]


def test_stop_cuts_speech_off(fake_tts, fake_sd):
    original = FakeStream.write

    def write_then_stop(self, data):
        original(self, data)
        fake_tts.stop()

    FakeStream.write = write_then_stop
    try:
        assert fake_tts.speak("One. Two. Three.") is False
    finally:
        FakeStream.write = original
    assert [e for e in fake_sd if e[0] == "write"] == [("write", RATE // 10)]
    assert ("abort",) in fake_sd


def test_stop_before_speech_starts_is_not_lost(fake_tts, fake_sd):
    epoch = fake_tts.epoch  # caller snapshots, then hands speak() to a thread...
    fake_tts.stop()  # ...and "Lyra, stop" lands before the thread runs
    assert fake_tts.speak("One. Two.", epoch=epoch) is False
    assert not [e for e in fake_sd if e[0] == "write"]


def test_stop_while_idle_does_not_mute_next_reply(fake_tts, fake_sd):
    fake_tts.stop()
    assert fake_tts.speak("One.") is True


def test_nothing_to_say_opens_no_stream(fake_tts, fake_sd):
    assert fake_tts.speak("   ") is True
    assert fake_sd == []


# --- chat integration -------------------------------------------------------


class FakeConsole:
    def __init__(self, inputs):
        self.inputs = list(inputs)
        self.printed: list[str] = []

    def print(self, text=""):
        self.printed.append(str(text))

    def input(self, prompt=""):
        if not self.inputs:
            raise EOFError
        return self.inputs.pop(0)


class FakeAgent:
    def __init__(self, config, confirm=None):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def ask(self, text):
        yield f"reply to {text}"


class RecordingSpeaker:
    def __init__(self):
        self.said: list[str] = []

    def speak(self, text):
        self.said.append(text)
        return True

    def stop(self):
        pass


def run_chat(inputs, speaker, monkeypatch):
    monkeypatch.setattr(chat_mod, "Agent", FakeAgent)
    console = FakeConsole(inputs)
    asyncio.run(chat_mod.chat(Config(), console, speaker=speaker))
    return console


def test_chat_speaks_every_reply(monkeypatch):
    speaker = RecordingSpeaker()
    run_chat(["hi", "open notepad", "exit"], speaker, monkeypatch)
    assert speaker.said == ["reply to hi", "reply to open notepad"]


def test_chat_mute_and_unmute(monkeypatch):
    speaker = RecordingSpeaker()
    run_chat(["/mute", "a", "/unmute", "b"], speaker, monkeypatch)
    assert speaker.said == ["reply to b"]


def test_chat_survives_speaker_errors(monkeypatch):
    class Broken:
        def speak(self, text):
            raise OSError("no audio device")

        def stop(self):
            pass

    console = run_chat(["hi"], Broken(), monkeypatch)
    assert any("reply to hi" in p for p in console.printed)
    assert any("couldn't speak" in p for p in console.printed)


def test_cancel_stops_speech():
    import threading

    started, stopped = threading.Event(), threading.Event()

    class Slow:
        def speak(self, text):
            started.set()
            stopped.wait(5)
            return False

        def stop(self):
            stopped.set()

    async def main():
        task = asyncio.create_task(chat_mod.say(Slow(), "long reply", FakeConsole([])))
        await asyncio.to_thread(started.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(main())
    assert stopped.is_set()


def test_make_speaker_off_when_disabled():
    config = Config(voice=VoiceConfig(speak_replies=False))
    assert chat_mod.make_speaker(config, FakeConsole([])) is None


def test_make_speaker_falls_back_to_text(monkeypatch):
    def boom(self):
        raise OSError("offline")

    monkeypatch.setattr(PiperTTS, "load", boom)
    console = FakeConsole([])
    assert chat_mod.make_speaker(Config(), console) is None
    assert "Voice off" in console.printed[0]


# --- the real voice (only when the model has been downloaded) ---------------

REAL_MODEL = tts_mod.MODELS_DIR / f"{tts_mod.DEFAULT_VOICE}.onnx"


@pytest.mark.skipif(not REAL_MODEL.exists(), reason="Piper voice not downloaded")
def test_real_piper_voice_is_not_silent(tmp_path: Path):
    tts = PiperTTS()
    audio = tts.synthesize("Hello Boss, Lyra is online.")
    assert len(audio) > tts.sample_rate  # more than a second of speech
    assert not is_silent(audio)
