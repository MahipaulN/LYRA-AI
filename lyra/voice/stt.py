"""Speech-to-text: microphone capture + faster-whisper on the GPU.

faster-whisper (CTranslate2) needs cuBLAS 12 and cuDNN 9. They come from the
``nvidia-cublas-cu12`` / ``nvidia-cudnn-cu12`` pip wheels, whose DLLs are put on
the search path before the model loads. If CUDA still fails, we fall back to the
CPU (int8) so Lyra keeps working, just slower.

Audio everywhere in LYRA's ear is 16 kHz mono float32 in [-1, 1].
"""

from __future__ import annotations

import logging
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from lyra.config import PROJECT_ROOT

if TYPE_CHECKING:
    from faster_whisper import WhisperModel

    from lyra.config import VoiceConfig

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000
MODELS_DIR = PROJECT_ROOT / "models" / "whisper"


def add_cuda_dll_dirs() -> list[Path]:
    """Make the pip-installed cuBLAS/cuDNN DLLs findable (Windows). Returns dirs added."""
    if sys.platform != "win32":
        return []
    added = []
    for root in map(Path, sys.path):
        nvidia = root / "nvidia"
        if not nvidia.is_dir():
            continue
        for bin_dir in nvidia.glob("*/bin"):
            if str(bin_dir) not in os.environ.get("PATH", ""):
                os.add_dll_directory(str(bin_dir))
                os.environ["PATH"] = f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"
                added.append(bin_dir)
    return added


def to_mono_16k(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Any int16/float audio (mono or multi-channel) -> 16 kHz mono float32."""
    samples = audio.astype(np.float32)
    if audio.dtype == np.int16:
        samples /= 32768.0
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    if sample_rate != SAMPLE_RATE and samples.size:
        n_out = round(samples.size * SAMPLE_RATE / sample_rate)
        x_old = np.linspace(0.0, 1.0, samples.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
        samples = np.interp(x_new, x_old, samples).astype(np.float32)
    return samples


@dataclass
class Transcript:
    text: str
    language: str
    seconds: float  # time spent transcribing
    audio_seconds: float


class WhisperSTT:
    """faster-whisper wrapper; loads the model once and keeps it on the GPU."""

    def __init__(
        self,
        model: str = "small",
        device: str = "cuda",
        language: str | None = "en",
        models_dir: Path = MODELS_DIR,
    ) -> None:
        self.model_name = model
        self.device = device
        self.language = language
        self.models_dir = Path(models_dir)
        self._model: WhisperModel | None = None

    @classmethod
    def from_config(cls, voice: VoiceConfig) -> WhisperSTT:
        return cls(voice.stt_model, voice.stt_device, voice.stt_language)

    def _load(self, device: str) -> WhisperModel:
        # Windows without Developer Mode can't symlink the HF cache; that's fine, just noisy.
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        from faster_whisper import WhisperModel

        compute = "float16" if device == "cuda" else "int8"
        return WhisperModel(
            self.model_name,
            device=device,
            compute_type=compute,
            download_root=str(self.models_dir),
        )

    @property
    def model(self) -> WhisperModel:
        if self._model is None:
            if self.device == "cuda":
                add_cuda_dll_dirs()
                try:
                    self._model = self._load("cuda")
                    # cuDNN/cuBLAS load lazily: run once now so a broken setup fails here.
                    self._transcribe(self._model, np.zeros(SAMPLE_RATE, dtype=np.float32))
                except Exception as e:  # noqa: BLE001  any CUDA failure -> CPU
                    log.warning("CUDA speech-to-text failed (%s); using the CPU", e)
                    self.device = "cpu"
                    self._model = None
            if self._model is None:
                self._model = self._load(self.device)
        return self._model

    def load(self) -> WhisperSTT:
        """Load (and on first run download) the model now; warms up the GPU."""
        _ = self.model
        return self

    def _transcribe(
        self, model: WhisperModel, audio: np.ndarray, prompt: str | None = None
    ) -> tuple[str, str]:
        segments, info = model.transcribe(
            audio,
            language=self.language,
            initial_prompt=prompt,
            beam_size=1,  # greedy: much faster, barely less accurate for commands
            vad_filter=False,  # Silero VAD runs before us (voice/vad.py)
            condition_on_previous_text=False,
        )
        text = " ".join(s.text.strip() for s in segments).strip()
        return text, info.language

    def transcribe(
        self, audio: np.ndarray, sample_rate: int = SAMPLE_RATE, prompt: str | None = None
    ) -> Transcript:
        """Transcribe audio (any rate / channels / int16 or float).

        ``prompt`` primes Whisper with likely words, e.g. "Lyra." so the wake word is
        spelled right instead of "Layra".
        """
        samples = to_mono_16k(audio, sample_rate)
        start = time.perf_counter()
        text, language = self._transcribe(self.model, samples, prompt)
        return Transcript(
            text=text,
            language=language,
            seconds=time.perf_counter() - start,
            audio_seconds=samples.size / SAMPLE_RATE,
        )


class Microphone:
    """Default input device as a stream of 16 kHz mono float32 blocks."""

    def __init__(self, block_ms: int = 32, device: int | str | None = None) -> None:
        # 32 ms = 512 samples, the block size Silero VAD expects at 16 kHz.
        self.block = SAMPLE_RATE * block_ms // 1000
        self.device = device

    def record(self, seconds: float) -> np.ndarray:
        """Record a fixed number of seconds (blocking)."""
        import sounddevice as sd

        audio = sd.rec(
            int(seconds * SAMPLE_RATE),
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            device=self.device,
        )
        sd.wait()
        return audio[:, 0]

    def blocks(self):
        """Yield blocks forever (until the generator is closed)."""
        import sounddevice as sd

        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=self.block,
            device=self.device,
        ) as stream:
            while True:
                data, _overflowed = stream.read(self.block)
                yield data[:, 0].copy()
