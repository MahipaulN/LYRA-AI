"""Text-to-speech with Piper: Lyra's voice, offline and free.

The voice model (.onnx + .json) is downloaded once from the official
rhasspy/piper-voices repo into ``models/piper/`` (gitignored).

Audio is played sentence by sentence: the first sentence starts playing while
the rest is still being synthesized, so long replies start talking quickly.
"""

from __future__ import annotations

import re
import threading
import time
import wave
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from lyra.config import PROJECT_ROOT

if TYPE_CHECKING:  # heavy import, loaded lazily
    from piper_tts import PiperVoice

    from lyra.config import VoiceConfig

DEFAULT_VOICE = "en_US-lessac-medium"
MODELS_DIR = PROJECT_ROOT / "models" / "piper"
SENTENCE_PAUSE = 0.2  # seconds of silence between sentences


def clean_for_speech(text: str) -> str:
    """Strip markdown and other things that sound wrong when read aloud."""
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)  # code blocks are not spoken
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)  # [label](url) -> label
    text = re.sub(r"https?://\S+", "a link", text)
    # headings and list bullets
    text = re.sub(r"^\s{0,3}(#{1,6}|[-*+]|\d+\.)\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"[*_~]{1,3}", "", text)  # bold / italic / strike
    # units: "17-30°C" -> "17 to 30 degrees", "10 km/h" -> "10 kilometres per hour"
    text = re.sub(r"(\d)\s*(?:-|–|to)\s*(-?\d+)\s*°", r"\1 to \2°", text)
    text = re.sub(r"\s*°\s*C\b", " degrees", text)
    text = re.sub(r"\s*°\s*F\b", " degrees Fahrenheit", text)
    text = text.replace("°", " degrees")
    text = re.sub(r"(\d)\s*km/h\b", r"\1 kilometres per hour", text)
    return " ".join(text.split())


def is_silent(audio: np.ndarray, threshold: float = 0.01) -> bool:
    """True if int16 or float audio has (almost) no signal."""
    if audio.size == 0:
        return True
    samples = audio.astype(np.float32)
    if audio.dtype == np.int16:
        samples /= 32768.0
    return float(np.sqrt(np.mean(samples**2))) < threshold


class PiperTTS:
    """Piper voice: synthesize text to int16 audio and play it."""

    def __init__(
        self,
        voice: str = DEFAULT_VOICE,
        models_dir: Path = MODELS_DIR,
        length_scale: float | None = None,
    ) -> None:
        self.voice_name = voice
        self.models_dir = Path(models_dir)
        self.length_scale = length_scale  # >1 slower, <1 faster; None = voice default
        self._voice: PiperVoice | None = None
        # Every stop() bumps the epoch. speak() is cancelled when the epoch moves past the
        # one it started with, so a stop() that lands just before speech begins still counts
        # (take ``epoch`` before handing speak() to a thread), and a stop() while idle does
        # not silence the next reply.
        self._epoch = 0
        self._lock = threading.Lock()
        self.last_audio_start: float | None = None

    @classmethod
    def from_config(cls, voice: VoiceConfig) -> PiperTTS:
        speed = voice.tts_speed
        return cls(voice.tts_voice, length_scale=None if speed == 1.0 else 1.0 / speed)

    @property
    def model_path(self) -> Path:
        return self.models_dir / f"{self.voice_name}.onnx"

    def ensure_model(self) -> Path:
        """Download the voice from rhasspy/piper-voices if it is not on disk yet."""
        config = self.model_path.with_suffix(".onnx.json")
        if not (self.model_path.exists() and config.exists()):
            from piper_tts.download_voices import download_voice

            self.models_dir.mkdir(parents=True, exist_ok=True)
            self.voice_name = download_voice(self.voice_name, self.models_dir)
        return self.model_path

    @property
    def voice(self) -> PiperVoice:
        if self._voice is None:
            from piper_tts import PiperVoice

            self._voice = PiperVoice.load(self.ensure_model())
        return self._voice

    def load(self) -> PiperTTS:
        """Load (and on first run download) the voice now instead of on first use."""
        _ = self.voice
        return self

    @property
    def sample_rate(self) -> int:
        return self.voice.config.sample_rate

    def stream(self, text: str) -> Iterator[np.ndarray]:
        """Yield int16 audio, one chunk per sentence."""
        from piper_tts import SynthesisConfig

        text = clean_for_speech(text)
        if not text:
            return
        syn = SynthesisConfig(length_scale=self.length_scale)
        pause = np.zeros(int(self.sample_rate * SENTENCE_PAUSE), dtype=np.int16)
        for i, chunk in enumerate(self.voice.synthesize(text, syn_config=syn)):
            audio = chunk.audio_int16_array
            yield np.concatenate([pause, audio]) if i else audio

    def synthesize(self, text: str) -> np.ndarray:
        """Whole utterance as one int16 array (empty if nothing to say)."""
        chunks = list(self.stream(text))
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int16)

    def to_wav(self, text: str, path: Path | str) -> Path:
        path = Path(path)
        audio = self.synthesize(text)
        with wave.open(str(path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(self.sample_rate)
            wav.writeframes(audio.tobytes())
        return path

    @property
    def epoch(self) -> int:
        """Current stop epoch; pass it to ``speak`` to make that call cancellable from now."""
        return self._epoch

    def speak(self, text: str, epoch: int | None = None) -> bool:
        """Say ``text`` out loud; blocks until done. Returns False if stopped early."""
        import sounddevice as sd

        start = self._epoch if epoch is None else epoch
        stopped = lambda: self._epoch != start
        stream = None
        try:
            for audio in self.stream(text):
                if stopped():
                    return False
                if stream is None:
                    stream = sd.OutputStream(samplerate=self.sample_rate, channels=1, dtype="int16")
                    stream.start()
                    self.last_audio_start = time.perf_counter()  # for the latency log
                # Write in ~0.1 s blocks so stop() takes effect quickly.
                block = self.sample_rate // 10
                for i in range(0, len(audio), block):
                    if stopped():
                        return False
                    stream.write(audio[i : i + block])
            return True
        finally:
            if stream is not None:
                if stopped():
                    stream.abort()
                else:
                    stream.stop()
                stream.close()

    def stop(self) -> None:
        """Cut off any speech in progress or already handed to ``speak``."""
        with self._lock:
            self._epoch += 1


def chime_audio(rate: int = 22050) -> np.ndarray:
    """Two short rising tones (~0.18 s): "I'm listening" for push-to-talk."""
    out = []
    for freq in (660.0, 880.0):
        t = np.arange(int(rate * 0.08)) / rate
        tone = np.sin(2 * np.pi * freq * t) * np.hanning(t.size) * 0.25
        out += [tone, np.zeros(int(rate * 0.01))]
    return (np.concatenate(out) * 32767).astype(np.int16)


def chime() -> None:
    """Play the listening chime without blocking."""
    import sounddevice as sd

    sd.play(chime_audio(), 22050)
