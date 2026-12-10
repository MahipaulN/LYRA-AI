"""The ear: wake word -> end of speech -> Whisper check, over a stream of mic blocks.

Runs synchronously on an iterator of 16 kHz float32 blocks (512 samples), so it
can live in its own thread next to the async brain:

- ``wait_for_wake``: VAD and the wake-word detector see every block; the last
  ~1.5 s is kept. When the detector fires, ``on_trigger`` is called at once (so
  speech can be cut immediately), the utterance is recorded until the user stops
  talking (starting from the kept audio, so "Lyra" itself is included), and
  Whisper must hear "Lyra" in it. "Lyra, open notepad" returns the request too.
- ``listen_request``: record one utterance (after "Yes, Boss?") and transcribe it.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Protocol

import numpy as np

from lyra.voice.vad import CHUNK_MS, EndpointConfig, Endpointer, EndReason, Utterance
from lyra.voice.wakeword import match_wake_word

if TYPE_CHECKING:
    from lyra.config import VoiceConfig

RING_MS = 1500  # audio kept from before the detector fires ("Lyra" is ~0.5 s)
WAKE_PROMPT = "Lyra."  # primes Whisper to spell the name right when checking a wake


class Detector(Protocol):
    last_score: float

    def feed(self, block: np.ndarray) -> bool: ...

    def reset(self) -> None: ...


class Vad(Protocol):
    def __call__(self, block: np.ndarray) -> float: ...

    def reset(self) -> None: ...


class Stt(Protocol):
    def transcribe(self, audio: np.ndarray, *, prompt: str | None = None): ...  # -> .text


@dataclass
class Wake:
    score: float  # detector score when it fired
    heard: str  # full transcript, e.g. "Lyra, open notepad."
    request: str  # what came after "Lyra" ("" for a bare "Lyra")
    speech_end: float  # perf_counter() when the user stopped talking
    stt_seconds: float


@dataclass
class Heard:
    text: str  # "" if nothing was said
    reason: EndReason
    speech_end: float
    stt_seconds: float


class WakeListener:
    def __init__(self, detector: Detector, vad: Vad, stt: Stt, voice: VoiceConfig) -> None:
        self.detector = detector
        self.vad = vad
        self.stt = stt
        self.endpoint = EndpointConfig.from_config(voice)
        self.rejected = 0  # detector fired but Whisper didn't hear "Lyra"
        self.rejected_texts: list[str] = []  # what Whisper heard instead (for tuning)
        self._ring: deque[tuple[np.ndarray, float]] = deque(maxlen=RING_MS // CHUNK_MS)

    def _transcribe(self, utt: Utterance, prompt: str | None = None) -> tuple[str, float]:
        if not utt.has_speech:
            return "", 0.0
        start = time.perf_counter()
        text = self.stt.transcribe(utt.audio, prompt=prompt).text.strip()
        return text, time.perf_counter() - start

    def _finish_utterance(
        self, blocks: Iterator[np.ndarray], endpointer: Endpointer
    ) -> Utterance:
        reason = EndReason.STREAM_ENDED
        for block in blocks:
            ended = endpointer.feed(block, self.vad(block))
            if ended is not None:
                reason = ended
                break
        return endpointer.utterance(reason)

    def wait_for_wake(
        self,
        blocks: Iterator[np.ndarray],
        on_trigger: Callable[[], None] | None = None,
        stop: threading.Event | None = None,
        on_reject: Callable[[str], None] | None = None,
    ) -> Wake | None:
        """Block until someone says "Lyra". None if the stream ends or ``stop`` is set."""
        for block in blocks:
            if stop is not None and stop.is_set():
                return None
            prob = self.vad(block)
            self._ring.append((block, prob))
            if not self.detector.feed(block):
                continue
            score = self.detector.last_score
            if on_trigger:
                on_trigger()
            # "Lyra" is already said, so a short no-speech timeout is enough.
            endpointer = Endpointer(replace(self.endpoint, no_speech_timeout=1.0))
            for b, p in self._ring:
                endpointer.feed(b, p)
            self._ring.clear()
            utt = self._finish_utterance(blocks, endpointer)
            speech_end = time.perf_counter()
            text, stt_s = self._transcribe(utt, WAKE_PROMPT)
            self.detector.reset()
            match = match_wake_word(text)
            if match.matched:
                return Wake(score, text, match.rest, speech_end, stt_s)
            self.rejected += 1
            self.rejected_texts.append(text)
            if on_reject:
                on_reject(text)
        return None

    def listen_request(self, blocks: Iterator[np.ndarray]) -> Heard:
        """Record one utterance (stops when the user stops) and transcribe it."""
        utt = self._finish_utterance(blocks, Endpointer(self.endpoint))
        speech_end = time.perf_counter()
        text, stt_s = self._transcribe(utt)
        self._ring.clear()
        self.detector.reset()
        return Heard(text, utt.reason, speech_end, stt_s)

    def skip_until(
        self, blocks: Iterator[np.ndarray], event: threading.Event, timeout: float = 10.0
    ) -> None:
        """Throw away mic audio until ``event`` is set (e.g. while Lyra says "Yes, Boss?")."""
        deadline = time.monotonic() + timeout
        for block in blocks:
            if event.is_set() or time.monotonic() > deadline:
                break
            self.vad(block)  # keep the VAD's state flowing
        self._ring.clear()
        self.detector.reset()
