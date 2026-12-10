"""LYRA entry point.

    uv run lyra          health check
    uv run lyra voice    talk to Lyra: say "Lyra", then your request
    uv run lyra chat     type to Lyra in the terminal
    uv run lyra say ...  speak a sentence with Lyra's voice (--wav FILE to save it)
    uv run lyra listen   record until you stop talking, then print what was heard
    uv run lyra wakeword train | record | test   the "Lyra" wake word
    uv run lyra latency  how fast she has been answering (logs/latency.jsonl)
"""

from __future__ import annotations

import argparse
import asyncio

from rich.console import Console

from lyra import __version__
from lyra.config import Config, load_config


def health(config: Config, console: Console) -> None:
    console.print(f"[bold magenta]{config.assistant.name}[/] v{__version__} is online.")
    console.print(f"Wake word: [cyan]{config.assistant.wake_word}[/]")
    console.print(f"Models: fast={config.models.fast}, smart={config.models.smart}")
    console.print(f"Speech-to-text: faster-whisper {config.voice.stt_model} on {config.voice.stt_device}")
    if config.secrets.anthropic_api_key:
        console.print(
            "[yellow]ANTHROPIC_API_KEY is set - LYRA ignores it and uses your Pro login.[/]"
        )
    else:
        console.print("[green]Using your Claude Pro login (no API key).[/]")
    console.print(f"Ready, {config.assistant.user_title}.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="lyra", description="LYRA voice assistant")
    sub = parser.add_subparsers(dest="command")
    voice_p = sub.add_parser("voice", help="voice mode: say 'Lyra', then your request")
    voice_p.add_argument("--no-ui", action="store_true", help="no tray icon or overlay")
    sub.add_parser("chat", help="type to Lyra in the terminal")
    say_p = sub.add_parser("say", help="speak text with Lyra's voice")
    say_p.add_argument("text", nargs="+")
    say_p.add_argument("--wav", help="save to this WAV file instead of playing")
    listen_p = sub.add_parser("listen", help="record from the mic and transcribe it")
    listen_p.add_argument(
        "--seconds", type=float, help="record a fixed time instead of stopping on silence"
    )
    wake_p = sub.add_parser("wakeword", help="train, personalise or test the 'Lyra' wake word")
    wake_sub = wake_p.add_subparsers(dest="wake_command", required=True)
    train_p = wake_sub.add_parser("train", help="train the detector (~10-15 min)")
    train_p.add_argument("--positives", type=int, default=3000)
    train_p.add_argument("--negatives", type=int, default=8000)
    record_p = wake_sub.add_parser("record", help="record yourself saying 'Lyra'")
    record_p.add_argument("--count", type=int, default=20)
    wake_sub.add_parser("test", help="say 'Lyra' and see if she wakes")
    sub.add_parser("latency", help="summary of response times from the latency log")
    args = parser.parse_args(argv)

    console = Console()
    config = load_config()
    if args.command == "voice":
        if args.no_ui:
            config.ui.enabled = False
        voice(config, console)
    elif args.command == "chat":
        from lyra.chat import chat

        try:
            asyncio.run(chat(config, console))
        except KeyboardInterrupt:  # Ctrl+C: leave quietly, no traceback
            console.print(f"\nBye, {config.assistant.user_title}.")
    elif args.command == "say":
        say(config, " ".join(args.text), args.wav, console)
    elif args.command == "listen":
        listen(config, args.seconds, console)
    elif args.command == "latency":
        latency(config, console)
    elif args.command == "wakeword":
        from lyra.voice import wakeword_cli

        if args.wake_command == "train":
            wakeword_cli.train_cmd(console, args.positives, args.negatives)
        elif args.wake_command == "record":
            wakeword_cli.record_cmd(config, console, args.count)
        else:
            wakeword_cli.test_cmd(config, console)
    else:
        health(config, console)


def voice(config: Config, console: Console) -> None:
    from lyra.voice.loop import run_voice
    from lyra.voice.wakeword import WakeModelMissingError

    error: BaseException | None = None
    try:
        if config.ui.enabled:
            from lyra.ui.app import run_with_ui

            error = run_with_ui(config, console)
        else:
            asyncio.run(run_voice(config, console))
    except WakeModelMissingError as e:
        error = e
    except KeyboardInterrupt:
        pass
    if isinstance(error, WakeModelMissingError):
        console.print(f"[yellow]{error}[/]")
    elif error is not None and not isinstance(error, KeyboardInterrupt):
        console.print(f"[red]Voice mode stopped: {error}[/]")
    console.print(f"Bye, {config.assistant.user_title}.")


def latency(config: Config, console: Console) -> None:
    from lyra.voice.latency import LatencyLog, summarize

    rows = LatencyLog(config.ui.latency_log).read()
    if not rows:
        console.print("No requests logged yet. Use [bold]uv run lyra voice[/] first.")
        return
    labels = {
        "stt_s": "speech-to-text",
        "first_reply_s": "first reply",
        "first_audio_s": "voice starts",
        "total_s": "turn done",
    }
    console.print(f"Last {min(len(rows), 50)} of {len(rows)} requests (seconds after you stop):")
    for key, stats in summarize(rows).items():
        console.print(
            f"  {labels[key]:<15} median {stats['median']:.2f}  p90 {stats['p90']:.2f}  (n={stats['n']})"
        )


def listen(config: Config, seconds: float | None, console: Console) -> None:
    from lyra.voice.stt import Microphone, WhisperSTT

    console.print(f"Loading faster-whisper {config.voice.stt_model}...")
    stt = WhisperSTT.from_config(config.voice).load()
    mic = Microphone()
    if seconds:
        console.print(f"[bold]Speak now[/] ({seconds:g} s)...")
        audio = mic.record(seconds)
    else:
        from lyra.voice.vad import EndpointConfig, SileroVAD, record_utterance

        vad = SileroVAD()
        console.print("[bold]Speak now[/] (stops when you stop talking)...")
        blocks = mic.blocks()
        try:
            utterance = record_utterance(blocks, vad, EndpointConfig.from_config(config.voice))
        finally:
            blocks.close()
        console.print(f"[dim]stopped: {utterance.reason}, {utterance.audio.size / 16000:.1f} s[/]")
        if not utterance.has_speech:
            console.print("Heard: [cyan](nothing)[/]")
            return
        audio = utterance.audio
    result = stt.transcribe(audio)
    console.print(f"Heard: [cyan]{result.text or '(nothing)'}[/]")
    console.print(f"[dim]{result.seconds:.2f} s on {stt.device}[/]")


def say(config: Config, text: str, wav: str | None, console: Console) -> None:
    from lyra.voice.tts import PiperTTS

    tts = PiperTTS.from_config(config.voice)
    if wav:
        console.print(f"Saved {tts.to_wav(text, wav)}")
    else:
        tts.speak(text)


if __name__ == "__main__":
    main()
