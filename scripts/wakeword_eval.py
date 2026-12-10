"""Measure the wake word on fresh audio: does "Lyra" wake her, and does normal talk not?

    uv run python scripts/wakeword_eval.py

Streams Piper speech through the real detector + Whisper check, as the voice loop
does: "Lyra" said by speakers chosen at random, and a long stretch of everyday
talk (including Lyra's own voice and look-alike names). Reports detections,
triggers and confirmed false wakes.
"""

from __future__ import annotations

import time

import numpy as np
from piper_tts import SynthesisConfig
from rich.console import Console

from lyra.config import load_config
from lyra.voice.stt import SAMPLE_RATE, WhisperSTT, to_mono_16k
from lyra.voice.tts import PiperTTS
from lyra.voice.vad import CHUNK, SileroVAD
from lyra.voice.wake_listener import WakeListener
from lyra.voice.wakeword import WakeWordDetector
from lyra.voice.wakeword_train import EVERYDAY, LYRA_REPLIES

TALK = EVERYDAY + LYRA_REPLIES + [
    "Laura said she would call back later.", "My friend Myra is a doctor.",
    "That guy is such a liar.", "Let's watch a movie about the Libra constellation.",
]  # fmt: skip


def speech(voice: PiperTTS, text: str, speaker: int | None) -> np.ndarray:
    cfg = SynthesisConfig(speaker_id=speaker)
    chunks = [c.audio_int16_array for c in voice.voice.synthesize(text, syn_config=cfg)]
    return to_mono_16k(np.concatenate(chunks), voice.sample_rate) * 0.6


def stream(parts: list[np.ndarray], gap: float = 1.2) -> list[np.ndarray]:
    rng = np.random.default_rng(1)
    pause = np.zeros(int(gap * SAMPLE_RATE), dtype=np.float32)
    audio = np.concatenate([x for p in parts for x in (p, pause)])
    audio = audio + rng.normal(0, 0.003, audio.size).astype(np.float32)
    return [audio[i : i + CHUNK] for i in range(0, audio.size - CHUNK, CHUNK)]


def main() -> None:
    console = Console()
    config = load_config()
    stt = WhisperSTT.from_config(config.voice).load()
    multi = PiperTTS("en_US-libritts_r-medium").load()
    british = PiperTTS("en_GB-vctk-medium").load()
    lyra = PiperTTS(config.voice.tts_voice).load()
    rng = np.random.default_rng(42)

    # --- "Lyra" from 30 random speakers ---
    wake_parts = []
    for i in range(30):
        voice = multi if i % 3 else british
        n = voice.voice.config.num_speakers
        wake_parts.append(speech(voice, rng.choice(["Lyra.", "Hey Lyra.", "Lyra?"]), int(rng.integers(n))))
    det = WakeWordDetector.from_config(config.voice)
    ear = WakeListener(det, SileroVAD(), stt, config.voice)
    blocks = iter(stream(wake_parts))
    wakes = 0
    while ear.wait_for_wake(blocks) is not None:
        wakes += 1
    console.print(f"'Lyra' x30 (random speakers): woke {wakes}/30, rejected {ear.rejected_texts}")

    # --- everyday talk: other people, then Lyra's own voice (matters for barge-in) ---
    others = [speech(multi, t, int(rng.integers(multi.voice.config.num_speakers))) for t in TALK]
    own = [speech(lyra, t, None) for t in TALK]
    for label, parts in (("other people talking", others), ("Lyra's own voice", own)):
        ear = WakeListener(WakeWordDetector.from_config(config.voice), SileroVAD(), stt, config.voice)
        chunks = stream(parts, gap=0.5)
        minutes = len(chunks) * CHUNK / SAMPLE_RATE / 60
        blocks = iter(chunks)
        false_wakes = []
        t0 = time.perf_counter()
        while (w := ear.wait_for_wake(blocks)) is not None:
            false_wakes.append(w.heard)
        triggers = ear.rejected + len(false_wakes)
        console.print(
            f"{label} ({minutes:.1f} min): detector triggers {triggers} "
            f"({triggers / minutes:.1f}/min), false wakes after Whisper {len(false_wakes)} "
            f"{false_wakes} [dim]({time.perf_counter() - t0:.0f} s)[/]"
        )


if __name__ == "__main__":
    main()
