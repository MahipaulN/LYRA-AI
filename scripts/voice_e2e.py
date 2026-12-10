"""End-to-end check of the voice loop with the real models, no microphone needed.

    uv run python scripts/voice_e2e.py

A different Piper speaker plays "the user" into a scripted mic stream (real time,
with background noise). Everything else is real: the trained wake word, Silero VAD,
Whisper on the GPU, the Agent on the Claude Pro login (it really opens Notepad),
and Piper for Lyra's replies (synthesized at full length, but not played aloud).

Checks: bare "Lyra" -> "Yes, Boss?" -> request -> answer; a one-breath request;
"Lyra, stop" while she is talking cuts her off and cancels the task.
"""

from __future__ import annotations

import asyncio
import threading
import time

import numpy as np
from rich.console import Console

from lyra.brain.agent import Agent
from lyra.config import load_config
from lyra.voice.loop import Event, VoiceAssistant, ear_loop
from lyra.voice.stt import SAMPLE_RATE, WhisperSTT, to_mono_16k
from lyra.voice.tts import PiperTTS
from lyra.voice.vad import CHUNK, SileroVAD
from lyra.voice.wake_listener import WakeListener
from lyra.voice.wakeword import WakeWordDetector

USER_VOICE = "en_US-libritts_r-medium"
USER_SPEAKER = 123

# (seconds of quiet before, what the user says)
SCRIPT = [
    (1.5, "Lyra."),
    (3.5, "What is two plus two?"),  # after "Yes, Boss?" has been said
    (9.0, "Lyra, open notepad."),
    (10.0, "Lyra, tell me a long story about the moon and the sea."),
    (6.0, "Lyra, stop."),
    (6.0, ""),
]


class SilentPiper:
    """Real Piper synthesis; 'plays' by waiting the audio's length, and honours stop()."""

    def __init__(self, tts: PiperTTS):
        self.tts = tts
        self._epoch = 0
        self.log: list[tuple[str, str]] = []

    @property
    def epoch(self) -> int:
        return self._epoch

    def speak(self, text: str, epoch: int | None = None) -> bool:
        start = self._epoch if epoch is None else epoch
        for chunk in self.tts.stream(text):
            deadline = time.monotonic() + chunk.size / self.tts.sample_rate
            while time.monotonic() < deadline:
                if self._epoch != start:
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


def mic_stream(script: list[tuple[float, np.ndarray]], stop: threading.Event):
    """Yield 512-sample blocks in real time: noise, with the user's lines mixed in."""
    rng = np.random.default_rng(0)
    audio = []
    for quiet, line in script:
        audio.append(np.zeros(int(quiet * SAMPLE_RATE), dtype=np.float32))
        audio.append(line)
    stream = np.concatenate(audio)
    stream = stream + rng.normal(0, 0.003, stream.size).astype(np.float32)
    start = time.monotonic()
    for i in range(0, stream.size - CHUNK, CHUNK):
        if stop.is_set():
            return
        wait = start + i / SAMPLE_RATE - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        yield stream[i : i + CHUNK]


async def main() -> int:
    console = Console()
    config = load_config()
    console.print("Loading models...")
    detector = WakeWordDetector.from_config(config.voice)
    stt = WhisperSTT.from_config(config.voice).load()
    lyra = SilentPiper(PiperTTS.from_config(config.voice).load())
    user_tts = PiperTTS(USER_VOICE).load()
    script = [(q, user_audio(user_tts, t) if t else np.zeros(0, np.float32)) for q, t in SCRIPT]
    listener = WakeListener(detector, SileroVAD(), stt, config.voice)

    async with Agent(config) as agent:
        loop = asyncio.get_running_loop()
        events: asyncio.Queue[Event] = asyncio.Queue()
        prompt_done, stop = threading.Event(), threading.Event()
        assistant = VoiceAssistant(agent, lyra, config, console, prompt_done)

        def post(e: Event) -> None:
            loop.call_soon_threadsafe(events.put_nowait, e)

        ear = threading.Thread(
            target=ear_loop,
            args=(listener, mic_stream(script, stop), post, prompt_done, stop),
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
        "'Lyra, stop' started nothing new": len(assistant.requests) == 3,
        "no false wakes from noise": listener.rejected <= 1,
    }
    console.print(f"requests: {assistant.requests}\nsaid: {said}\ncut: {cut}\nWhisper-rejected triggers: {listener.rejected_texts}")
    for name, ok in checks.items():
        console.print(f"{'[green]PASS' if ok else '[red]FAIL'}[/] {name}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
