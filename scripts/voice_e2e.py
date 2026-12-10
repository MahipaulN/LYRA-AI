"""End-to-end check of the voice loop with the real models, no microphone needed.

    uv run python scripts/voice_e2e.py

A different Piper speaker plays "the user" into a scripted mic stream (real time,
with background noise). Lyra's own replies are mixed back into the mic at 30%
volume, like laptop speakers, so barge-in is tested against her echo. Everything else is real: the trained wake word, Silero VAD,
Whisper on the GPU, the Agent on the Claude Pro login (it really opens Notepad),
and Piper for Lyra's replies (synthesized at full length, but not played aloud).

Checks: bare "Lyra" -> "Yes, Boss?" -> request -> answer; a one-breath request;
"Lyra, stop" while she is talking cuts her off and cancels the task; push-to-talk
(the hotkey's event) with no wake word; a typed request; every request in the
latency log.
"""

from __future__ import annotations

import asyncio
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
from rich.console import Console

from lyra.brain.agent import Agent
from lyra.config import load_config
from lyra.voice.latency import LatencyLog
from lyra.voice.loop import Command, Event, VoiceAssistant, ear_loop
from lyra.voice.stt import SAMPLE_RATE, WhisperSTT, to_mono_16k
from lyra.voice.tts import PiperTTS
from lyra.voice.vad import CHUNK, SileroVAD
from lyra.voice.wake_listener import WakeListener
from lyra.voice.wakeword import WakeWordDetector

USER_VOICE = "en_US-libritts_r-medium"
USER_SPEAKER = 123

# (seconds of quiet before, what the user says[, action at the start of the line])
# "ptt" presses push-to-talk 1 s before the line; "type:<text>" types a request then.
SCRIPT = [
    (1.5, "Lyra."),
    (3.5, "What is two plus two?"),  # after "Yes, Boss?" has been said
    (9.0, "Lyra, open notepad."),
    (10.0, "Lyra, tell me a long story about the moon and the sea."),
    (6.0, "Lyra, stop."),
    (6.0, "What is ten minus three?", "ptt"),  # no wake word
    (10.0, "", "type:What is the capital of France?"),
    (10.0, ""),
]


ECHO = 0.3  # how loud Lyra's voice is in the mic (laptop speakers)


class Echo:
    """Lyra's speech as the mic hears it, on the mic stream's clock."""

    def __init__(self, seconds: float = 120.0):
        self.track = np.zeros(int(seconds * SAMPLE_RATE), dtype=np.float32)
        self.start = time.monotonic()

    def play(self, audio16k: np.ndarray, at: float) -> None:
        i = int((at - self.start) * SAMPLE_RATE)
        n = max(0, min(audio16k.size, self.track.size - i))
        self.track[i : i + n] += audio16k[:n] * ECHO

    def cut(self, at: float) -> None:
        self.track[int((at - self.start) * SAMPLE_RATE) :] = 0.0


class SilentPiper:
    """Real Piper synthesis; 'plays' into the echo track in real time, honours stop()."""

    def __init__(self, tts: PiperTTS, echo: Echo):
        self.tts = tts
        self.echo = echo
        self._epoch = 0
        self.log: list[tuple[str, str]] = []

    @property
    def epoch(self) -> int:
        return self._epoch

    def speak(self, text: str, epoch: int | None = None) -> bool:
        start = self._epoch if epoch is None else epoch
        for i, chunk in enumerate(self.tts.stream(text)):
            now = time.monotonic()
            if i == 0:
                self.last_audio_start = time.perf_counter()
            self.echo.play(to_mono_16k(chunk, self.tts.sample_rate), now)
            deadline = now + chunk.size / self.tts.sample_rate
            while time.monotonic() < deadline:
                if self._epoch != start:
                    self.echo.cut(time.monotonic())
                    self.log.append(("cut", text))
                    return False
                time.sleep(0.01)
        self.log.append(("said", text))
        return True

    def stop(self) -> None:
        self._epoch += 1


def user_audio(tts: PiperTTS, text: str) -> np.ndarray:
    from piper_tts import SynthesisConfig

    chunks = [
        c.audio_int16_array
        for c in tts.voice.synthesize(text, syn_config=SynthesisConfig(speaker_id=USER_SPEAKER))
    ]
    return to_mono_16k(np.concatenate(chunks), tts.sample_rate) * 0.6


def mic_stream(
    script: list[tuple[float, np.ndarray, str]],
    stop: threading.Event,
    echo: Echo,
    act: dict[str, object],
):
    """Yield 512-sample blocks in real time: noise, the user's lines, and Lyra's echo.

    Script actions fire at their moment in the stream ("ptt", "type:...").
    """
    rng = np.random.default_rng(0)
    audio = []
    actions: dict[int, str] = {}
    pos = 0
    for quiet, line, action in script:
        audio.append(np.zeros(int(quiet * SAMPLE_RATE), dtype=np.float32))
        pos += int(quiet * SAMPLE_RATE)
        if action:
            actions[(max(0, pos - SAMPLE_RATE)) // CHUNK * CHUNK] = action
        audio.append(line)
        pos += line.size
    stream = np.concatenate(audio)
    stream = stream + rng.normal(0, 0.003, stream.size).astype(np.float32)
    start = echo.start = time.monotonic()
    for i in range(0, stream.size - CHUNK, CHUNK):
        if stop.is_set():
            return
        wait = start + (i + CHUNK) / SAMPLE_RATE - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        action = actions.pop(i, None)
        if action == "ptt":
            act["ptt"].set()
        elif action and action.startswith("type:"):
            act["post"](Command("type", action[5:]))
        yield stream[i : i + CHUNK] + echo.track[i : i + CHUNK]


async def main() -> int:
    console = Console()
    config = load_config()
    console.print("Loading models...")
    detector = WakeWordDetector.from_config(config.voice)
    stt = WhisperSTT.from_config(config.voice).load()
    echo = Echo()
    lyra = SilentPiper(PiperTTS.from_config(config.voice).load(), echo)
    user_tts = PiperTTS(USER_VOICE).load()
    script = [
        (q, user_audio(user_tts, t) if t else np.zeros(0, np.float32), (rest or [""])[0])
        for q, t, *rest in SCRIPT
    ]
    listener = WakeListener(detector, SileroVAD(), stt, config.voice)

    async with Agent(config) as agent:
        loop = asyncio.get_running_loop()
        events: asyncio.Queue[Event] = asyncio.Queue()
        prompt_done, stop, ptt = threading.Event(), threading.Event(), threading.Event()
        log_path = Path(tempfile.mkdtemp()) / "latency.jsonl"
        chimes: list[int] = []
        assistant = VoiceAssistant(
            agent,
            lyra,
            config,
            console,
            prompt_done,
            chime=lambda: chimes.append(1),
            latency=LatencyLog(log_path),
        )

        def post(e: Event) -> None:
            loop.call_soon_threadsafe(events.put_nowait, e)

        ear = threading.Thread(
            target=ear_loop,
            args=(
                listener,
                mic_stream(script, stop, echo, {"ptt": ptt, "post": post}),
                post,
                prompt_done,
                stop,
                lambda: assistant.speaking,
                None,
                ptt,
            ),
            daemon=True,
        )
        started = time.perf_counter()
        ear.start()
        await assistant.run(events)
        stop.set()
        console.print(f"[dim]ran {time.perf_counter() - started:.0f} s[/]")

    said = [t for kind, t in lyra.log if kind == "said"]
    cut = [t for kind, t in lyra.log if kind == "cut"]
    checks = {
        "bare 'Lyra' -> 'Yes, Boss?'": "Yes, Boss?" in said,
        "follow-up answered (2+2)": any("four" in t.lower() or "4" in t for t in said),
        "one-breath 'open notepad' answered": any("notepad" in t.lower() for t in said),
        "'Lyra, stop' cut her off mid-story": bool(cut),
        "'Lyra, stop' started nothing new": len(assistant.requests) == 5,
        "her own echo never cut her off (only 'Lyra, stop' did)": len(cut) == 1,
        "push-to-talk (no wake word) answered 10-3": bool(chimes)
        and any("seven" in t.lower() or "7" in t for t in said),
        "typed request answered (Paris)": any("paris" in t.lower() for t in said),
        "every request in the latency log": [r["source"] for r in LatencyLog(log_path).read()]
        == ["follow_up", "wake", "wake", "push_to_talk", "typed"],
    }
    for row in LatencyLog(log_path).read():
        console.print(
            f"[dim]{row['source']:>12}: stt {row['stt_s']:.2f}  reply {row['first_reply_s']}"
            f"  voice {row['first_audio_s']}  done {row['total_s']}[/]"
        )
    console.print(f"requests: {assistant.requests}\nsaid: {said}\ncut: {cut}\nWhisper-rejected triggers (harmless, nothing cut): {listener.rejected_texts}")
    for name, ok in checks.items():
        console.print(f"{'[green]PASS' if ok else '[red]FAIL'}[/] {name}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
