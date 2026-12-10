import sys
import types

import numpy as np
import pytest

from lyra import main as entry
from lyra.config import VoiceConfig
from lyra.voice import tts as tts_mod
from lyra.voice import vad as vad_mod
from lyra.voice.vad import (
    CHUNK,
    CHUNK_MS,
    EndpointConfig,
    Endpointer,
    EndReason,
    SileroVAD,
    record_utterance,
    split_blocks,
)

SPEECH, QUIET = 0.9, 0.05


def blocks_for(ms: int) -> int:
    return ms // CHUNK_MS


def feed(endpointer: Endpointer, probs: list[float]) -> tuple[EndReason | None, int]:
    """Feed probabilities; returns (end reason, blocks consumed)."""
    for i, p in enumerate(probs, 1):
        reason = endpointer.feed(np.full(CHUNK, p, dtype=np.float32), p)
        if reason is not None:
            return reason, i
    return None, len(probs)


# --- endpointer state machine -----------------------------------------------


def test_stops_after_silence_following_speech():
    ep = Endpointer(EndpointConfig(silence_ms=700))
    probs = [QUIET] * 10 + [SPEECH] * 30 + [QUIET] * 100
    reason, used = feed(ep, probs)
    assert reason is EndReason.SILENCE
    assert used == 10 + 30 + blocks_for(700) + 1  # 21.9 blocks of 32 ms -> 22nd ends it


def test_short_pause_mid_sentence_does_not_stop():
    ep = Endpointer(EndpointConfig(silence_ms=700))
    probs = [SPEECH] * 20 + [QUIET] * blocks_for(400) + [SPEECH] * 20 + [QUIET] * 40
    reason, used = feed(ep, probs)
    assert reason is EndReason.SILENCE
    assert used > 20 + blocks_for(400) + 20  # both phrases kept


def test_blip_does_not_start_recording():
    ep = Endpointer(EndpointConfig(min_speech_ms=250, no_speech_timeout=2.0))
    probs = ([SPEECH] * 3 + [QUIET] * 10) * 10  # 96 ms coughs
    reason, _ = feed(ep, probs)
    assert reason is EndReason.NO_SPEECH
    assert not ep.started


def test_no_speech_timeout():
    ep = Endpointer(EndpointConfig(no_speech_timeout=1.0))
    reason, used = feed(ep, [QUIET] * 1000)
    assert reason is EndReason.NO_SPEECH
    assert used == int(np.ceil(1.0 * 16000 / CHUNK))
    assert ep.utterance(reason).audio.size == 0
    assert not ep.utterance(reason).has_speech


def test_max_length_cuts_off():
    ep = Endpointer(EndpointConfig(max_seconds=2.0))
    reason, _ = feed(ep, [SPEECH] * 1000)
    assert reason is EndReason.MAX_LENGTH
    assert ep.utterance(reason).audio.size == pytest.approx(2.0 * 16000, abs=CHUNK)


def test_pre_roll_kept_before_speech():
    ep = Endpointer(EndpointConfig(pre_roll_ms=320, min_speech_ms=256, silence_ms=320))
    probs = [0.01] * 30 + [SPEECH] * 10 + [QUIET] * 20
    reason, _ = feed(ep, probs)
    audio = ep.utterance(reason).audio.reshape(-1, CHUNK)[:, 0]
    pre = blocks_for(320)
    assert np.allclose(audio[:pre], 0.01)  # quiet lead-in kept
    assert np.allclose(audio[pre : pre + 10], SPEECH)  # then the speech


def test_hysteresis_middle_values_keep_talking():
    ep = Endpointer(EndpointConfig(threshold=0.5, neg_threshold=0.35, silence_ms=320))
    probs = [SPEECH] * 10 + [0.4] * 50 + [QUIET] * 20
    reason, used = feed(ep, probs)
    assert reason is EndReason.SILENCE
    assert used == 10 + 50 + blocks_for(320)  # 0.4 is neither speech nor silence


def test_speech_seconds_counted():
    ep = Endpointer(EndpointConfig(min_speech_ms=256, silence_ms=320))
    reason, _ = feed(ep, [SPEECH] * 31 + [QUIET] * 20)
    assert ep.utterance(reason).speech_seconds == pytest.approx(31 * CHUNK / 16000)


def test_config_from_voice_settings():
    cfg = EndpointConfig.from_config(VoiceConfig(vad_threshold=0.6, end_silence_ms=500))
    assert cfg.threshold == 0.6
    assert cfg.neg_threshold == pytest.approx(0.45)
    assert cfg.silence_ms == 500


# --- record_utterance with a scripted VAD -----------------------------------


class ScriptedVAD:
    """Reads the probability straight out of the block (tests put it there)."""

    def __init__(self):
        self.resets = 0

    def reset(self):
        self.resets += 1

    def __call__(self, block):
        return float(block[0])


def test_record_utterance_stops_and_leaves_stream_unread():
    stream = iter([np.full(CHUNK, p, dtype=np.float32) for p in [SPEECH] * 20 + [QUIET] * 500])
    vad = ScriptedVAD()
    utt = record_utterance(stream, vad, EndpointConfig(silence_ms=320))
    assert utt.reason is EndReason.SILENCE
    assert vad.resets == 1
    assert len(list(stream)) > 400  # stopped early instead of reading everything


def test_record_utterance_stream_ends():
    stream = [np.full(CHUNK, SPEECH, dtype=np.float32)] * 20
    utt = record_utterance(stream, ScriptedVAD())
    assert utt.reason is EndReason.STREAM_ENDED
    assert utt.has_speech


def test_split_blocks_pads_tail():
    blocks = split_blocks(np.ones(CHUNK * 2 + 10, dtype=np.float32))
    assert len(blocks) == 3
    assert blocks[-1][:10].all() and not blocks[-1][10:].any()


# --- the real Silero model (bundled with faster-whisper) --------------------


def test_silero_rejects_wrong_block_size():
    with pytest.raises(ValueError, match="512"):
        SileroVAD()(np.zeros(100, dtype=np.float32))


def test_silero_silence_is_not_speech():
    vad = SileroVAD()
    probs = [vad(b) for b in split_blocks(np.zeros(16000, dtype=np.float32))]
    assert max(probs) < 0.2


def test_silero_reset_clears_state():
    vad = SileroVAD()
    vad(np.ones(CHUNK, dtype=np.float32) * 0.1)
    vad.reset()
    assert not vad._context.any()
    assert not vad._h.any()


REAL_VOICE = (tts_mod.MODELS_DIR / f"{tts_mod.DEFAULT_VOICE}.onnx").exists()


@pytest.mark.skipif(not REAL_VOICE, reason="Piper voice not downloaded")
def test_real_speech_then_silence_stops_by_itself():
    from lyra.voice.stt import SAMPLE_RATE, to_mono_16k

    tts = tts_mod.PiperTTS()
    speech = to_mono_16k(tts.synthesize("Lyra, open notepad please."), tts.sample_rate)
    rng = np.random.default_rng(1)
    lead = (rng.standard_normal(SAMPLE_RATE) * 0.003).astype(np.float32)
    tail = (rng.standard_normal(SAMPLE_RATE * 5) * 0.003).astype(np.float32)
    stream = iter(split_blocks(np.concatenate([lead, speech, tail])))

    utt = record_utterance(stream, SileroVAD())

    assert utt.reason is EndReason.SILENCE
    seconds = utt.audio.size / SAMPLE_RATE
    speech_seconds = speech.size / SAMPLE_RATE
    # pre-roll + speech + ~0.7 s of quiet, not the whole 5 s tail
    assert speech_seconds < seconds < speech_seconds + 1.5
    assert len(list(stream)) > 3 * SAMPLE_RATE / CHUNK


# --- CLI --------------------------------------------------------------------


def test_listen_uses_vad_by_default(monkeypatch, capsys):
    class FakeSTT:
        device = "cpu"

        @classmethod
        def from_config(cls, voice):
            return cls()

        def load(self):
            return self

        def transcribe(self, audio):
            return types.SimpleNamespace(text=f"{audio.size} samples", seconds=0.1)

    class FakeMic:
        closed = False

        def blocks(self):
            try:
                for p in [SPEECH] * 20 + [QUIET] * 1000:
                    yield np.full(CHUNK, p, dtype=np.float32)
            finally:
                FakeMic.closed = True

    import lyra.voice.stt as stt_mod

    monkeypatch.setattr(stt_mod, "WhisperSTT", FakeSTT)
    monkeypatch.setattr(stt_mod, "Microphone", FakeMic)
    monkeypatch.setattr(vad_mod, "SileroVAD", ScriptedVAD)
    entry.main(["listen"])
    out = capsys.readouterr().out
    assert "stopped: silence" in out
    assert "samples" in out
    assert FakeMic.closed  # mic released


def test_listen_reports_nothing_heard(monkeypatch, capsys):
    import lyra.voice.stt as stt_mod

    class FakeSTT:
        device = "cpu"

        @classmethod
        def from_config(cls, voice):
            return cls()

        def load(self):
            return self

        def transcribe(self, audio):  # pragma: no cover - must not be called
            raise AssertionError("transcribed silence")

    class QuietMic:
        def blocks(self):
            while True:
                yield np.full(CHUNK, QUIET, dtype=np.float32)

    monkeypatch.setattr(stt_mod, "WhisperSTT", FakeSTT)
    monkeypatch.setattr(stt_mod, "Microphone", QuietMic)
    monkeypatch.setattr(vad_mod, "SileroVAD", ScriptedVAD)
    monkeypatch.setitem(sys.modules, "lyra.voice.vad", vad_mod)
    entry.main(["listen"])
    assert "(nothing)" in capsys.readouterr().out
