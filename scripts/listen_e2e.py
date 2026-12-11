"""End-to-end check of listen mode (Ctrl+L) with the real models, no microphone needed.

    uv run python scripts/listen_e2e.py

Same set-up as ``voice_e2e.py``: another Piper speaker plays "the user" into a
real-time mic stream with noise, and Lyra's replies are mixed back in at 30%
(laptop speakers). Real Whisper, VAD, Agent sessions on the Claude Pro login.

Checks: Ctrl+L on -> two questions back to back are both answered, worked on at
the same time; talk that isn't for her gets no answer; her own echo never becomes
a request; "Lyra, stop" cuts a long answer; Ctrl+L off -> no more requests heard.
"""

from __future__ import annotations

import asyncio
import contextlib
import sys
import threading
import time
from pathlib import Path

import numpy as np
from rich.console import Console

sys.path.insert(0, str(Path(__file__).parent))
from voice_e2e import USER_VOICE, Echo, SilentPiper, user_audio

from lyra.brain.agent import Agent
from lyra.brain.pool import BrainPool
from lyra.config import load_config
from lyra.voice.loop import Command, Event, VoiceAssistant, ear_loop
from lyra.voice.stt import SAMPLE_RATE, WhisperSTT
from lyra.voice.tts import PiperTTS
from lyra.voice.vad import CHUNK, SileroVAD
from lyra.voice.wake_listener import WakeListener
from lyra.voice.wakeword import WakeWordDetector

# (seconds of quiet before, what the user says, action 1 s before the line)
SCRIPT = [
    (2.0, "", "listen"),  # Ctrl+L
    (1.5, "What is two plus two?", ""),
    (1.2, "And what is the capital of Japan?", ""),  # while the first is being worked on
    (7.0, "Okay, I will call you back after lunch.", ""),  # on the phone, not for her
    (7.0, "Tell me a long story about the moon and the sea.", ""),
    (5.0, "Lyra, stop.", ""),
    (4.0, "", "listen"),  # Ctrl+L again: off
    (1.5, "What is five plus five?", ""),  # not heard: no wake word, mode off
    (6.0, "", ""),
]


def mic_stream(script, stop: threading.Event, echo: Echo, post):
    rng = np.random.default_rng(1)
    audio, actions, pos = [], {}, 0
    for quiet, line, action in script:
        audio.append(np.zeros(int(quiet * SAMPLE_RATE), dtype=np.float32))
        pos += int(quiet * SAMPLE_RATE)
        if action:
            actions[max(0, pos - SAMPLE_RATE) // CHUNK * CHUNK] = action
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
        if actions.pop(i, None) == "listen":
            post(Command("listen"))
        yield stream[i : i + CHUNK] + echo.track[i : i + CHUNK]


async def main() -> int:
    console = Console(record=True)
    config = load_config()
    console.print("Loading models...")
    stt = WhisperSTT.from_config(config.voice).load()
    echo = Echo()
    lyra = SilentPiper(PiperTTS.from_config(config.voice).load(), echo)
    user_tts = PiperTTS(USER_VOICE).load()
    script = [
        (q, user_audio(user_tts, t) if t else np.zeros(0, np.float32), a) for q, t, a in SCRIPT
    ]
    listener = WakeListener(WakeWordDetector.from_config(config.voice), SileroVAD(), stt, config.voice)

    async with contextlib.AsyncExitStack() as sessions, Agent(config) as agent:

        async def new_session() -> Agent:
            return await sessions.enter_async_context(Agent(config))

        pool = BrainPool(agent, new_session, config.ui.listen_parallel)
        loop = asyncio.get_running_loop()
        events: asyncio.Queue[Event] = asyncio.Queue()
        prompt_done, stop, listen_on = threading.Event(), threading.Event(), threading.Event()
        assistant = VoiceAssistant(
            agent, lyra, config, console, prompt_done, pool=pool, listen_on=listen_on
        )

        def post(e: Event) -> None:
            loop.call_soon_threadsafe(events.put_nowait, e)

        ear = threading.Thread(
            target=ear_loop,
            args=(
                listener,
                mic_stream(script, stop, echo, post),
                post,
                prompt_done,
                stop,
                lambda: assistant.speaking,
                None,
                None,
                listen_on,
            ),
            daemon=True,
        )
        started = time.perf_counter()
        ear.start()
        await assistant.run(events)
        stop.set()
        console.print(f"[dim]ran {time.perf_counter() - started:.0f} s, {pool.started} sessions[/]")

    said = [t for kind, t in lyra.log if kind == "said"]
    cut = [t for kind, t in lyra.log if kind == "cut"]
    printed = console.export_text()
    requests = [r.lower() for r in assistant.requests]
    checks = {
        "2+2 answered": any("four" in t.lower() or "4" in t for t in said),
        "capital of Japan answered": any("tokyo" in t.lower() for t in said),
        "worked on in parallel (a second session was used)": pool.started >= 2,
        "phone talk got no answer": "(not for me" in printed,
        "'Lyra, stop' cut the story": bool(cut),
        "her echo never became a request (exactly 4 requests)": len(requests) == 4,
        "after Ctrl+L off nothing more was heard": not any("five" in r for r in requests),
    }
    console.print(f"requests: {assistant.requests}\nsaid: {said}\ncut: {cut}")
    for name, ok in checks.items():
        console.print(f"{'[green]PASS' if ok else '[red]FAIL'}[/] {name}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
