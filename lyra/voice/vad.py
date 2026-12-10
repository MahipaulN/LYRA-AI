"""End-of-speech detection with Silero VAD.

Uses the Silero VAD ONNX model that ships inside faster-whisper, run with
onnxruntime on the CPU (about 0.1 ms per 32 ms block), so no PyTorch is needed.

``record_utterance`` reads 512-sample (32 ms) blocks from the microphone and
stops by itself once the user has been quiet for ``silence_ms`` after speaking.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from lyra.voice.stt import SAMPLE_RATE

if TYPE_CHECKING:
    from lyra.config import VoiceConfig

CHUNK = 512  # samples per block at 16 kHz (32 ms); what Silero expects
CONTEXT = 64  # samples of the previous block fed with each block
CHUNK_MS = CHUNK * 1000 // SAMPLE_RATE


def default_model_path() -> Path:
    from faster_whisper.utils import get_assets_path

    return Path(get_assets_path()) / "silero_vad_v6.onnx"


class SileroVAD:
    """Streaming Silero VAD: speech probability for each 512-sample block."""

    def __init__(self, model_path: Path | str | None = None) -> None:
        import onnxruntime

        opts = onnxruntime.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        opts.log_severity_level = 4
        self.session = onnxruntime.InferenceSession(
            str(model_path or default_model_path()),
            providers=["CPUExecutionProvider"],
            sess_options=opts,
        )
        self.reset()

    def reset(self) -> None:
        """Forget the recurrent state (call between utterances)."""
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._context = np.zeros(CONTEXT, dtype=np.float32)

    def __call__(self, block: np.ndarray) -> float:
        if block.shape != (CHUNK,):
            raise ValueError(f"VAD needs blocks of {CHUNK} samples, got {block.shape}")
        block = block.astype(np.float32, copy=False)
        x = np.concatenate([self._context, block])[None, :]
        probs, self._h, self._c = self.session.run(None, {"input": x, "h": self._h, "c": self._c})
        self._context = block[-CONTEXT:].copy()
        return float(np.asarray(probs).reshape(-1)[0])


class EndReason(StrEnum):
    SILENCE = "silence"  # user stopped talking: the normal case
    MAX_LENGTH = "max_length"  # talked for too long; cut off
    NO_SPEECH = "no_speech"  # nobody said anything before the timeout
    STREAM_ENDED = "stream_ended"  # the audio source ran out


@dataclass
class EndpointConfig:
    threshold: float = 0.5  # probability that counts as speech
    neg_threshold: float = 0.35  # below this counts as silence (hysteresis)
    min_speech_ms: int = 250  # shorter blips (a cough, a click) don't start a recording
    silence_ms: int = 700  # quiet this long after speaking = done
    pre_roll_ms: int = 300  # audio kept from just before speech started
    max_seconds: float = 15.0
    no_speech_timeout: float = 8.0

    @classmethod
    def from_config(cls, voice: VoiceConfig) -> EndpointConfig:
        return cls(
            threshold=voice.vad_threshold,
            neg_threshold=max(0.0, voice.vad_threshold - 0.15),
            silence_ms=voice.end_silence_ms,
            max_seconds=voice.max_utterance_s,
            no_speech_timeout=voice.no_speech_timeout_s,
        )


@dataclass
class Utterance:
    audio: np.ndarray  # 16 kHz mono float32: pre-roll + speech + trailing silence
    reason: EndReason
    speech_seconds: float

    @property
    def has_speech(self) -> bool:
        return self.speech_seconds > 0


class Endpointer:
    """State machine: feed (block, probability) pairs; it says when the utterance ends."""

    def __init__(self, config: EndpointConfig | None = None) -> None:
        self.cfg = config or EndpointConfig()
        self._pre_roll: deque[np.ndarray] = deque(maxlen=max(1, self.cfg.pre_roll_ms // CHUNK_MS))
        self._blocks: list[np.ndarray] = []
        self._candidate: list[np.ndarray] = []  # possible speech start, not yet confirmed
        self.started = False
        self._speech_blocks = 0
        self._silent_blocks = 0
        self._total_blocks = 0

    def _ms(self, blocks: int) -> int:
        return blocks * CHUNK_MS

    def feed(self, block: np.ndarray, prob: float) -> EndReason | None:
        """Add one block; returns why the utterance ended, or None to keep listening."""
        cfg = self.cfg
        self._total_blocks += 1
        seconds = self._total_blocks * CHUNK / SAMPLE_RATE

        if not self.started:
            if prob >= cfg.threshold:
                self._candidate.append(block)
                if self._ms(len(self._candidate)) >= cfg.min_speech_ms:
                    self.started = True
                    self._blocks = [*self._pre_roll, *self._candidate]
                    self._speech_blocks = len(self._candidate)
                    self._candidate = []
            else:
                for b in self._candidate:  # it was only a blip
                    self._pre_roll.append(b)
                self._candidate = []
                self._pre_roll.append(block)
                if seconds >= cfg.no_speech_timeout:
                    return EndReason.NO_SPEECH
            return None

        self._blocks.append(block)
        if prob >= cfg.threshold:
            self._speech_blocks += 1
            self._silent_blocks = 0
        # Below neg_threshold is silence; between the thresholds keeps a silence run going.
        elif prob < cfg.neg_threshold or self._silent_blocks:
            self._silent_blocks += 1

        if self._ms(self._silent_blocks) >= cfg.silence_ms:
            return EndReason.SILENCE
        if len(self._blocks) * CHUNK / SAMPLE_RATE >= cfg.max_seconds:
            return EndReason.MAX_LENGTH
        return None

    def utterance(self, reason: EndReason) -> Utterance:
        blocks = self._blocks if self.started else []
        audio = np.concatenate(blocks) if blocks else np.zeros(0, dtype=np.float32)
        return Utterance(audio, reason, self._speech_blocks * CHUNK / SAMPLE_RATE)


def record_utterance(
    blocks: Iterable[np.ndarray],
    vad: SileroVAD,
    config: EndpointConfig | None = None,
) -> Utterance:
    """Listen to ``blocks`` until the user finishes speaking (or a limit is hit)."""
    vad.reset()
    endpointer = Endpointer(config)
    reason = EndReason.STREAM_ENDED
    for block in blocks:
        ended = endpointer.feed(block, vad(block))
        if ended is not None:
            reason = ended
            break
    return endpointer.utterance(reason)


def split_blocks(audio: np.ndarray) -> list[np.ndarray]:
    """Cut 16 kHz audio into whole 512-sample blocks (the tail is zero-padded)."""
    pad = (-audio.size) % CHUNK
    audio = np.concatenate([audio.astype(np.float32), np.zeros(pad, dtype=np.float32)])
    return list(audio.reshape(-1, CHUNK))
