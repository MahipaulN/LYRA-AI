"""LYRA entry point.

    uv run lyra          health check
    uv run lyra chat     talk to Lyra in the terminal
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
    sub.add_parser("chat", help="talk to Lyra in the terminal")
    args = parser.parse_args(argv)

    console = Console()
    config = load_config()
    if args.command == "chat":
        from lyra.chat import chat

        try:
            asyncio.run(chat(config, console))
        except KeyboardInterrupt:  # Ctrl+C: leave quietly, no traceback
            console.print(f"\nBye, {config.assistant.user_title}.")
    else:
        health(config, console)


if __name__ == "__main__":
    main()
