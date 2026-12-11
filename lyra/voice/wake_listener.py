"""The ear: wake word -> end of speech -> Whisper check, over a stream of mic blocks.

Runs synchronously on an iterator of 16 kHz float32 blocks (512 samples), so it
can live in its own thread next to the async brain:

- ``wait_for_wake``: VAD and the wake-word detector see every block; the last
  ~1.5 s is kept. When the detector fires, the utterance is recorded until the
  user stops talking (starting from the kept audio, so "Lyra" itself is
  included), and Whisper must hear "Lyra" in it. "Lyra, open notepad" returns
  the request too.
- While Lyra is talking (``is_speaking``), her own voice reaches the mic, so a
  trigger is checked first: 1.2 s more audio, then Whisper. Only a confirmed
  "Lyra" cuts her off (``on_trigger``); "Lyra, stop" returns right there. A false
  trigger on her voice therefore never interrupts her, which also lets the
  detector be more sensitive while she talks (``wake_threshold_speaking``).
- ``listen_request``: record one utterance (after "Yes, Boss?") and transcribe it.
- ``listen_continuous``: listen mode (Ctrl+L): no wake word, every utterance is
  transcribed and returned, until the mode is switched off.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Protocol

import numpy as np

from lyra.voice.vad import CHUNK_MS, SAMPLE_RATE, EndpointConfig, Endpointer, EndReason, Utterance
from lyra.voice.wakeword import is_stop_command, match_wake_word

if TYPE_CHECKING:
    from lyra.config import VoiceConfig

RING_MS = 1500  # audio kept from before the detector fires ("Lyra" is ~0.5 s)
ECHO_TAIL_S = 1.5  # listen mode: speech starting this soon after she stopped may be echo
VERIFY_MS = 1200  # while Lyra talks: audio collected after a trigger before checking it
# Primes Whisper with the name and the usual shape of a command. Tested on Mahi's own
# recordings: Whisper medium heard "Lyra" in 19/20 with this, 0/20 with no prompt.
WAKE_PROMPT = "Lyra, open Chrome. Lyra, stop. Hi Lyra."


class Detector(Protocol):
    last_score: float
    threshold: float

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
    push_to_talk: bool = False  # the hotkey, not the wake word: the request comes next
    listen_mode: bool = False  # listen mode was switched on: hand over to listen_continuous


@dataclass
class Heard:
    text: str  # "" if nothing was said
    reason: EndReason
    speech_end: float
    stt_seconds: float
    while_speaking: bool = False  # Lyra talked during it, so it may hold her own echo
    named: bool = False  # listen mode: "Lyra" confirmed in it (said over her: barge-in)


class _ListenMode(Exception):
    """Listen mode was switched on while waiting for the wake word."""


class _PushToTalk(Exception):
    """The hotkey was pressed in the middle of recording something else."""


class WakeListener:
    def __init__(self, detector: Detector, vad: Vad, stt: Stt, voice: VoiceConfig) -> None:
        self.detector = detector
        self.vad = vad
        self.stt = stt
        self.endpoint = EndpointConfig.from_config(voice)
        self.rejected = 0  # detector fired but Whisper didn't hear "Lyra"
        self.rejected_texts: list[str] = []  # what Whisper heard instead (for tuning)
        self.threshold = detector.threshold
        self.speaking_threshold = voice.wake_threshold_speaking
        self._ring: deque[tuple[np.ndarray, float]] = deque(maxlen=RING_MS // CHUNK_MS)
        self._ptt: threading.Event | None = None  # checked inside recordings too
        self._listen: threading.Event | None = None  # listen mode on (checked the same way)

    def _check_ptt(self) -> None:
        if self._ptt is not None and self._ptt.is_set():
            raise _PushToTalk
        if self._listen is not None and self._listen.is_set():
            raise _ListenMode

    def _transcribe(self, utt: Utterance, prompt: str | None = None) -> tuple[str, float]:
        if not utt.has_speech:
            return "", 0.0
        start = time.perf_counter()
        text = self.stt.transcribe(utt.audio, prompt=prompt).text.strip()
        return text, time.perf_counter() - start

    def _finish_utterance(self, blocks: Iterator[np.ndarray], endpointer: Endpointer) -> Utterance:
        reason = EndReason.STREAM_ENDED
        for block in blocks:
            self._check_ptt()
            ended = endpointer.feed(block, self.vad(block))
            if ended is not None:
                reason = ended
                break
        return endpointer.utterance(reason)

    def _feed_for(
        self, blocks: Iterator[np.ndarray], endpointer: Endpointer, ms: int
    ) -> EndReason | None:
        """Feed up to ``ms`` of audio; returns the end reason if the utterance ended."""
        for _ in range(ms // CHUNK_MS):
            self._check_ptt()
            block = next(blocks, None)
            if block is None:
                return EndReason.STREAM_ENDED
            ended = endpointer.feed(block, self.vad(block))
            if ended is not None:
                return ended
        return None

    def _reject(self, text: str, on_reject: Callable[[str], None] | None) -> None:
        self.rejected += 1
        self.rejected_texts.append(text)
        if on_reject:
            on_reject(text)  # before reset, so detector.last_score is still the trigger's
        self.detector.reset()

    def wait_for_wake(
        self,
        blocks: Iterator[np.ndarray],
        on_trigger: Callable[[], None] | None = None,
        stop: threading.Event | None = None,
        on_reject: Callable[[str], None] | None = None,
        is_speaking: Callable[[], bool] | None = None,
        paused: Callable[[], bool] | None = None,
        push_to_talk: threading.Event | None = None,
        listen_mode: threading.Event | None = None,
    ) -> Wake | None:
        """Block until someone says "Lyra". None if the stream ends or ``stop`` is set.

        Returns early with ``Wake(listen_mode=True)`` once ``listen_mode`` is set.
        """
        self._ptt = push_to_talk
        self._listen = listen_mode
        try:
            return self._wait(blocks, on_trigger, stop, on_reject, is_speaking, paused)
        except _PushToTalk:
            # Pressed while recording something else: drop that, the user wants to talk now.
            return self._push_to_talk_wake()
        except _ListenMode:
            self._ring.clear()
            self.detector.reset()
            return Wake(0.0, "", "", time.perf_counter(), 0.0, listen_mode=True)
        finally:
            self._ptt = None
            self._listen = None

    def _push_to_talk_wake(self) -> Wake:
        if self._ptt is not None:
            self._ptt.clear()
        self._ring.clear()
        self.detector.reset()
        return Wake(1.0, "", "", time.perf_counter(), 0.0, push_to_talk=True)

    def _wait(self, blocks, on_trigger, stop, on_reject, is_speaking, paused) -> Wake | None:
        blocks = iter(blocks)
        for block in blocks:
            if stop is not None and stop.is_set():
                return None
            self._check_ptt()
            if paused is not None and paused():
                self.vad(block)  # keep the VAD's state flowing; no wake word while paused
                self._ring.clear()
                continue
            speaking = bool(is_speaking and is_speaking())
            self.detector.threshold = self.speaking_threshold if speaking else self.threshold
            prob = self.vad(block)
            self._ring.append((block, prob))
            if not self.detector.feed(block):
                continue
            score = self.detector.last_score
            # "Lyra" is already said, so a short no-speech timeout is enough.
            endpointer = Endpointer(replace(self.endpoint, no_speech_timeout=1.0))
            for b, p in self._ring:
                endpointer.feed(b, p)
            self._ring.clear()

            if speaking:
                # Check it really was "Lyra" before cutting her off.
                ended = self._feed_for(blocks, endpointer, VERIFY_MS)
                text, stt_s = self._transcribe(
                    endpointer.utterance(EndReason.STREAM_ENDED), WAKE_PROMPT
                )
                match = match_wake_word(text)
                if not match.matched:
                    self._reject(text, None)  # nothing was cut, so nothing to repeat
                    continue
                if on_trigger:
                    on_trigger()
                if ended is not None or not match.rest or is_stop_command(match.rest):
                    self.detector.reset()  # "Lyra, stop" acts now, no waiting for silence
                    return Wake(score, text, match.rest, time.perf_counter(), stt_s)
                # A longer request ("Lyra, open notepad instead"): she's quiet now, let it end.
            elif on_trigger:
                on_trigger()

            utt = self._finish_utterance(blocks, endpointer)
            speech_end = time.perf_counter()
            text, stt_s = self._transcribe(utt, WAKE_PROMPT)
            self.detector.reset()
            match = match_wake_word(text)
            if match.matched:
                return Wake(score, text, match.rest, speech_end, stt_s)
            self._reject(text, on_reject)
        return None

    def listen_request(self, blocks: Iterator[np.ndarray]) -> Heard:
        """Record one utterance (stops when the user stops) and transcribe it."""
        utt = self._finish_utterance(blocks, Endpointer(self.endpoint))
        speech_end = time.perf_counter()
        text, stt_s = self._transcribe(utt)
        self._ring.clear()
        self.detector.reset()
        return Heard(text, utt.reason, speech_end, stt_s)

    def listen_continuous(
        self,
        blocks: Iterator[np.ndarray],
        active: Callable[[], bool],
        stop: threading.Event | None = None,
        is_speaking: Callable[[], bool] | None = None,
    ) -> Heard | None:
        """Listen mode: wait (as long as it takes) for the next utterance and transcribe it.

        Returns None once ``active()`` turns false with nothing said, or the stream
        ends. Switching the mode off mid-sentence still returns that sentence.

        While Lyra talks her echo keeps the VAD busy, so the user's words would only
        be heard when she pauses. The wake-word detector keeps running then: a
        "Lyra" it hears is checked with Whisper right away (as in ``wait_for_wake``)
        and returned at once (``named=True``), so "Lyra, stop" cuts her off.
        """
        blocks = iter(blocks)
        endpointer = Endpointer(replace(self.endpoint, no_speech_timeout=float("inf")))
        self.detector.reset()
        overlapped = False
        last_spoke = float("-inf")
        reason: EndReason | None = None
        for block in blocks:
            if (stop is not None and stop.is_set()) or not active():
                reason = EndReason.SILENCE
                break
            speaking = bool(is_speaking and is_speaking())
            now = time.monotonic()
            if speaking:
                last_spoke = now
                overlapped = True
            elif not endpointer.started:
                # Her echo (and its tail in the room) before the user started counts.
                overlapped = now - last_spoke < ECHO_TAIL_S
            reason = endpointer.feed(block, self.vad(block))
            if reason is not None:
                break
            self.detector.threshold = self.speaking_threshold if speaking else self.threshold
            if self.detector.feed(block) and speaking:
                heard = self._check_barge_in(blocks, endpointer)
                if heard is not None:
                    return heard
        else:
            reason = EndReason.STREAM_ENDED
        if not endpointer.started:
            return None
        utt = endpointer.utterance(reason)
        speech_end = time.perf_counter()
        text, stt_s = self._transcribe(utt, WAKE_PROMPT)
        return Heard(text, utt.reason, speech_end, stt_s, while_speaking=overlapped)

    def _check_barge_in(self, blocks: Iterator[np.ndarray], endpointer: Endpointer) -> Heard | None:
        """Detector fired while she talks (listen mode): was it really "Lyra"?

        Only the last ``RING_MS + VERIFY_MS`` are checked, as in ``wait_for_wake``:
        Whisper drops a short "Lyra, stop" at the end of many seconds of her echo.
        """
        ended = self._feed_for(blocks, endpointer, VERIFY_MS)
        utt = endpointer.utterance(ended or EndReason.SILENCE)
        tail = utt.audio[-(RING_MS + VERIFY_MS) * SAMPLE_RATE // 1000 :]
        start = time.perf_counter()
        text = self.stt.transcribe(tail, prompt=WAKE_PROMPT).text.strip() if tail.size else ""
        stt_s = time.perf_counter() - start
        self.detector.reset()
        if not match_wake_word(text).matched:
            self.rejected += 1
            self.rejected_texts.append(text)
            return None  # her own voice: keep recording as before
        return Heard(text, utt.reason, time.perf_counter(), stt_s, while_speaking=True, named=True)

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
