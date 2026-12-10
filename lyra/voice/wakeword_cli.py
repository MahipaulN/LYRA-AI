"""``uv run lyra wakeword train | record | test``."""

from __future__ import annotations

import time
import wave
from pathlib import Path

import numpy as np
from rich.console import Console

from lyra.config import Config
from lyra.voice.stt import SAMPLE_RATE
from lyra.voice.wakeword import DEFAULT_MODEL, SAMPLES_DIR


def save_wav(audio: np.ndarray, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm.tobytes())
    return path


def next_sample_path(samples_dir: Path = SAMPLES_DIR) -> Path:
    existing = sorted(samples_dir.glob("lyra_*.wav"))
    n = int(existing[-1].stem.split("_")[1]) + 1 if existing else 1
    return samples_dir / f"lyra_{n:03d}.wav"


def train_cmd(console: Console, n_pos: int, n_neg: int) -> None:
    from lyra.voice.wakeword_train import train

    console.print("Training the 'Lyra' wake word (takes ~10-15 min)...")
    train(DEFAULT_MODEL, n_pos=n_pos, n_neg=n_neg, log=lambda m: console.print(f"  {m}"))
    console.print("Done. Try it: [bold]uv run lyra wakeword test[/]")


def record_cmd(config: Config, console: Console, count: int) -> None:
    from lyra.voice.stt import Microphone
    from lyra.voice.vad import EndpointConfig, SileroVAD, record_utterance

    vad, mic = SileroVAD(), Microphone()
    cfg = EndpointConfig.from_config(config.voice)
    cfg.silence_ms = 500
    console.print(
        f"Recording {count} samples of you saying [bold]Lyra[/]. Vary it: normal, quick, "
        "louder, softer, from across the room. Ctrl+C to stop early."
    )
    saved = 0
    for i in range(count):
        console.print(f"[{i + 1}/{count}] Say [bold magenta]Lyra[/]...")
        blocks = mic.blocks()
        try:
            utt = record_utterance(blocks, vad, cfg)
        finally:
            blocks.close()
        if not utt.has_speech or utt.speech_seconds > 2.5:
            console.print("[yellow]  didn't catch a short 'Lyra'; try again[/]")
            continue
        path = save_wav(utt.audio, next_sample_path())
        saved += 1
        console.print(f"[dim]  saved {path.name} ({utt.speech_seconds:.1f} s)[/]")
        time.sleep(0.3)
    console.print(
        f"Saved {saved} samples to {SAMPLES_DIR}. Now retrain: [bold]uv run lyra wakeword train[/]"
    )


def test_cmd(config: Config, console: Console) -> None:
    from lyra.voice.stt import Microphone, WhisperSTT
    from lyra.voice.vad import SileroVAD
    from lyra.voice.wake_listener import WakeListener
    from lyra.voice.wakeword import WakeWordDetector

    console.print("Loading the wake word, Whisper and VAD...")
    listener = WakeListener(
        WakeWordDetector.from_config(config.voice),
        SileroVAD(),
        WhisperSTT.from_config(config.voice).load(),
        config.voice,
    )
    console.print("Say [bold magenta]Lyra[/] (or 'Lyra, open notepad'). Ctrl+C to stop.")
    blocks = Microphone().blocks()
    try:
        while True:
            wake = listener.wait_for_wake(
                blocks,
                on_reject=lambda heard: console.print(
                    f"[dim]  trigger (score {listener.detector.last_score:.2f}) but Whisper "
                    f"heard {heard!r}: ignored[/]"
                ),
            )
            if wake is None:
                break
            console.print(
                f"[green]WAKE[/] score {wake.score:.2f} heard [cyan]{wake.heard!r}[/] "
                f"request [bold]{wake.request or '(none)'}[/]"
            )
    except KeyboardInterrupt:
        pass
    finally:
        blocks.close()
        console.print(f"[dim]false triggers rejected by Whisper: {listener.rejected}[/]")
