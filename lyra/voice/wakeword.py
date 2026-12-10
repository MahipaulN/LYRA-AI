"""'Lyra' wake word.

Two stages, so the cheap one can run all the time and the accurate one only on a hit:

1. **openWakeWord** turns the mic stream into speech embeddings (its bundled
   melspectrogram + embedding ONNX models, CPU) and a small classifier trained for
   "Lyra" (``lyra.voice.wakeword_train``) scores the last ~1.3 s every 80 ms.
2. **Whisper** transcribes what was said when the detector fires; it only counts as
   a wake if the transcript contains "Lyra" (``match_wake_word``). The rest of the
   sentence is the request, so "Lyra, open notepad" works in one breath.

The classifier is a tiny MLP stored as ``models/wakeword/lyra.npz`` and run in numpy.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from lyra.config import PROJECT_ROOT

if TYPE_CHECKING:
    from openwakeword.utils import AudioFeatures

    from lyra.config import VoiceConfig

FRAME = 1280  # samples per openWakeWord step (80 ms at 16 kHz)
WINDOW = 16  # embedding frames per decision (~1.3 s of audio)
EMBED_DIM = 96
MODEL_DIR = PROJECT_ROOT / "models" / "wakeword"
DEFAULT_MODEL = MODEL_DIR / "lyra.npz"
SAMPLES_DIR = MODEL_DIR / "samples"  # the user's own "Lyra" recordings (training positives)

# How Whisper may spell "Lyra".
WAKE_SPELLINGS = (
    "lyra", "lira", "lyrah", "laira", "layra", "lyre", "leira", "lyro", "lyrra", "lairah",
)  # fmt: skip
_WAKE_RE = re.compile(r"\b(?:" + "|".join(WAKE_SPELLINGS) + r")\b", re.IGNORECASE)


@dataclass
class WakeMatch:
    matched: bool
    rest: str  # what was said after the wake word ("" for a bare "Lyra")


def match_wake_word(text: str) -> WakeMatch:
    """Was "Lyra" said? Returns it with the rest of the request.

    The wake word may be anywhere: when the user talks over Lyra, her own voice can
    be in the same recording before "Lyra, stop". The detector has already fired on
    the word itself, so this only confirms it.
    """
    m = _WAKE_RE.search(text)
    if not m:
        return WakeMatch(False, "")
    return WakeMatch(True, text[m.end() :].lstrip(" ,.!?;:-").strip())


STOP_PHRASES = {
    "stop", "stop it", "stop talking", "cancel", "cancel that", "never mind", "nevermind",
    "be quiet", "quiet", "shut up", "enough", "that's enough", "thats enough", "pause",
    "hold on", "wait", "ok stop", "okay stop", "no stop", "forget it", "leave it",
    # How Whisper mishears a short "stop" said over Lyra's voice; never real requests alone.
    "stuck", "stopped", "stops", "stock", "stomp", "stob", "stub", "top", "stoop",
}  # fmt: skip


def is_stop_command(text: str) -> bool:
    """"stop", "never mind", ... (and how Whisper mishears a short "stop")."""
    words = re.sub(r"[^\w\s']", " ", text.lower()).split()
    return " ".join(words) in STOP_PHRASES


class LyraClassifier:
    """Small MLP over openWakeWord embeddings, (N, 16, 96) -> P(wake word)."""

    def __init__(
        self,
        weights: list[np.ndarray],
        biases: list[np.ndarray],
        mean: np.ndarray,
        std: np.ndarray,
    ) -> None:
        self.weights = [w.astype(np.float32) for w in weights]
        self.biases = [b.astype(np.float32) for b in biases]
        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)

    def predict(self, features: np.ndarray) -> np.ndarray:
        x = features.reshape(len(features), -1).astype(np.float32)
        x = (x - self.mean) / self.std
        for w, b in zip(self.weights[:-1], self.biases[:-1], strict=True):
            x = np.maximum(x @ w + b, 0.0)  # ReLU
        logits = (x @ self.weights[-1] + self.biases[-1]).reshape(-1)
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))

    def save(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {"mean": self.mean, "std": self.std, "layers": np.array(len(self.weights))}
        for i, (w, b) in enumerate(zip(self.weights, self.biases, strict=True)):
            arrays[f"w{i}"], arrays[f"b{i}"] = w, b
        np.savez(path, **arrays)
        return path

    @classmethod
    def load(cls, path: Path | str) -> LyraClassifier:
        data = np.load(path)
        n = int(data["layers"])
        return cls(
            [data[f"w{i}"] for i in range(n)],
            [data[f"b{i}"] for i in range(n)],
            data["mean"],
            data["std"],
        )


class WakeModelMissingError(FileNotFoundError):
    pass


def to_int16(block: np.ndarray) -> np.ndarray:
    """16 kHz float32 [-1, 1] (or int16) -> int16, which openWakeWord expects."""
    if block.dtype == np.int16:
        return block
    return (np.clip(block, -1.0, 1.0) * 32767).astype(np.int16)


class WakeWordDetector:
    """Streaming detector. ``feed`` any-size 16 kHz blocks; True when "Lyra" is heard.

    Fires when the score stays at or above ``threshold`` for ``patience`` steps (80 ms
    each). Then it stays quiet for ``refractory_s`` and until the score drops below the
    threshold again, so one "Lyra" is one wake.
    """

    def __init__(
        self,
        classifier: LyraClassifier,
        threshold: float = 0.5,
        patience: int = 1,
        refractory_s: float = 1.5,
        features: AudioFeatures | None = None,
    ) -> None:
        self.classifier = classifier
        self.threshold = threshold
        self.patience = patience
        self.refractory = round(refractory_s * 16000 / FRAME)
        if features is None:
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # onnxruntime: no CUDA provider; CPU is fine
                from openwakeword.utils import AudioFeatures

                features = AudioFeatures()
        self.features = features
        self.last_score = 0.0
        self.reset()

    @classmethod
    def from_config(cls, voice: VoiceConfig, model_path: Path | None = None) -> WakeWordDetector:
        path = Path(model_path or voice.wake_model or DEFAULT_MODEL)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        if not path.exists():
            raise WakeModelMissingError(
                f"no wake-word model at {path}; run `uv run lyra wakeword train` first"
            )
        return cls(
            LyraClassifier.load(path),
            threshold=voice.wake_threshold,
            patience=voice.wake_patience,
        )

    def reset(self) -> None:
        """Forget recent audio (after a wake, or when listening resumes)."""
        self._pending = np.zeros(0, dtype=np.int16)
        self._hits = 0
        self._cooldown = 0
        self._armed = True
        self._steps = 0
        self.last_score = 0.0

    def feed(self, block: np.ndarray) -> bool:
        self._pending = np.concatenate([self._pending, to_int16(block)])
        woke = False
        while self._pending.size >= FRAME:
            frame, self._pending = self._pending[:FRAME], self._pending[FRAME:]
            if self._step(frame):
                woke = True
        return woke

    def _step(self, frame: np.ndarray) -> bool:
        self.features(frame)
        self._steps += 1
        if self._cooldown:
            self._cooldown -= 1
            return False
        # openWakeWord's feature buffer starts with ~1 s of padding; wait until it holds
        # only real audio so start-up noise can't trigger a wake.
        if self._steps < WINDOW:
            return False
        score = float(self.classifier.predict(self.features.get_features(WINDOW))[0])
        self.last_score = score
        if score < self.threshold:
            self._hits = 0
            self._armed = True
            return False
        self._hits += 1
        if self._armed and self._hits >= self.patience:
            self._hits = 0
            self._armed = False
            self._cooldown = self.refractory
            return True
        return False
