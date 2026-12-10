import sys
import types
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pytest

from lyra import main as entry
from lyra.config import VoiceConfig
from lyra.voice import stt as stt_mod
from lyra.voice import tts as tts_mod
from lyra.voice.stt import SAMPLE_RATE, Microphone, WhisperSTT, to_mono_16k

# --- audio conversion -------------------------------------------------------


def test_int16_scaled_to_float():
    out = to_mono_16k(np.array([0, 16384, -32768], dtype=np.int16), SAMPLE_RATE)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, [0.0, 0.5, -1.0])


def test_stereo_mixed_to_mono():
    stereo = np.array([[0.2, 0.4], [1.0, 0.0]], dtype=np.float32)
    np.testing.assert_allclose(to_mono_16k(stereo, SAMPLE_RATE), [0.3, 0.5])


def test_resampled_to_16k():
    one_second_22k = np.zeros(22050, dtype=np.int16)
    assert to_mono_16k(one_second_22k, 22050).size == SAMPLE_RATE


def test_empty_audio_ok():
    assert to_mono_16k(np.zeros(0, dtype=np.int16), 22050).size == 0


# --- model loading and transcription (fake faster-whisper) ------------------


@dataclass
class Seg:
    text: str


class FakeWhisper:
    instances: ClassVar[list["FakeWhisper"]] = []
    fail_on_cuda: ClassVar[bool] = False

    def __init__(self, name, device, compute_type, download_root):
        self.name, self.device, self.compute_type = name, device, compute_type
        self.calls: list[dict] = []
        FakeWhisper.instances.append(self)

    def transcribe(self, audio, **kwargs):
        if self.device == "cuda" and FakeWhisper.fail_on_cuda:
            raise RuntimeError("cudnn64_9.dll not found")
        self.calls.append({"samples": audio.size, **kwargs})
        info = types.SimpleNamespace(language="en")
        return iter([Seg(" Open "), Seg("notepad. ")]), info


@pytest.fixture
def fake_whisper(monkeypatch):
    FakeWhisper.instances = []
    FakeWhisper.fail_on_cuda = False
    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeWhisper))
    monkeypatch.setattr(stt_mod, "add_cuda_dll_dirs", list)
    return FakeWhisper


def test_cuda_uses_float16_and_warms_up(fake_whisper):
    stt = WhisperSTT("small", "cuda").load()
    model = fake_whisper.instances[0]
    assert (model.name, model.device, model.compute_type) == ("small", "cuda", "float16")
    assert len(model.calls) == 1  # warm-up run
    assert stt.device == "cuda"


def test_cuda_failure_falls_back_to_cpu(fake_whisper):
    fake_whisper.fail_on_cuda = True
    stt = WhisperSTT("small", "cuda").load()
    assert stt.device == "cpu"
    assert fake_whisper.instances[-1].compute_type == "int8"
    assert stt.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32)).text == "Open notepad."


def test_transcribe_joins_segments_and_times_it(fake_whisper):
    stt = WhisperSTT("small", "cpu")
    result = stt.transcribe(np.zeros(22050 * 2, dtype=np.int16), sample_rate=22050)
    assert result.text == "Open notepad."
    assert result.language == "en"
    assert result.audio_seconds == pytest.approx(2.0)
    assert result.seconds >= 0
    call = fake_whisper.instances[0].calls[-1]
    assert call["samples"] == 2 * SAMPLE_RATE
    assert call["language"] == "en"
    assert call["beam_size"] == 1


def test_model_loaded_once(fake_whisper):
    stt = WhisperSTT("small", "cpu")
    stt.transcribe(np.zeros(100, dtype=np.float32))
    stt.transcribe(np.zeros(100, dtype=np.float32))
    assert len(fake_whisper.instances) == 1


def test_from_config():
    stt = WhisperSTT.from_config(VoiceConfig(stt_model="medium", stt_device="cpu", stt_language=None))
    assert (stt.model_name, stt.device, stt.language) == ("medium", "cpu", None)


def test_cuda_dll_dirs_found(tmp_path, monkeypatch):
    if sys.platform != "win32":
        assert stt_mod.add_cuda_dll_dirs() == []
        return
    bin_dir = tmp_path / "nvidia" / "cudnn" / "bin"
    bin_dir.mkdir(parents=True)
    monkeypatch.setattr(sys, "path", [str(tmp_path)])
    monkeypatch.setenv("PATH", "C:\\Windows")
    monkeypatch.setattr(stt_mod.os, "add_dll_directory", lambda p: None)
    assert stt_mod.add_cuda_dll_dirs() == [bin_dir]
    assert str(bin_dir) in stt_mod.os.environ["PATH"]
    assert stt_mod.add_cuda_dll_dirs() == []  # not added twice


# --- microphone (fake sounddevice) ------------------------------------------


class FakeInputStream:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.n = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, frames):
        self.n += 1
        return np.full((frames, 1), self.n, dtype=np.float32), False


@pytest.fixture
def fake_sd(monkeypatch):
    module = types.SimpleNamespace(
        rec=lambda frames, **kw: np.ones((frames, 1), dtype=np.float32),
        wait=lambda: None,
        InputStream=FakeInputStream,
    )
    monkeypatch.setitem(sys.modules, "sounddevice", module)
    return module


def test_record_fixed_length(fake_sd):
    audio = Microphone().record(1.5)
    assert audio.shape == (int(1.5 * SAMPLE_RATE),)


def test_blocks_are_512_samples(fake_sd):
    blocks = Microphone().blocks()
    first, second = next(blocks), next(blocks)
    blocks.close()
    assert first.shape == (512,)
    assert first[0] == 1 and second[0] == 2


# --- CLI --------------------------------------------------------------------


def test_listen_command(monkeypatch, capsys, fake_whisper, fake_sd):
    entry.main(["listen", "--seconds", "1"])
    out = capsys.readouterr().out
    assert "Heard:" in out
    assert "Open notepad." in out


# --- the real model on the GPU (only when downloaded) -----------------------

REAL = (stt_mod.MODELS_DIR / "models--Systran--faster-whisper-small").exists() and (
    tts_mod.MODELS_DIR / f"{tts_mod.DEFAULT_VOICE}.onnx"
).exists()


@pytest.mark.skipif(not REAL, reason="faster-whisper small or the Piper voice not downloaded")
def test_real_round_trip_tts_to_stt():
    tts = tts_mod.PiperTTS()
    audio = tts.synthesize("Lyra, open Spotify and play some music.")
    result = WhisperSTT("small", "cuda").transcribe(audio, tts.sample_rate)
    words = result.text.lower().replace(",", "").replace(".", "").split()
    assert words == ["lyra", "open", "spotify", "and", "play", "some", "music"]
