"""LYRA entry point. For now: load config and confirm the setup is healthy."""

from __future__ import annotations

from rich.console import Console

from lyra import __version__
from lyra.config import load_config


def main() -> None:
    console = Console()
    config = load_config()
    console.print(f"[bold magenta]{config.assistant.name}[/] v{__version__} is online.")
    console.print(f"Wake word: [cyan]{config.assistant.wake_word}[/]")
    console.print(f"Models: fast={config.models.fast}, smart={config.models.smart}")
    console.print(f"Speech-to-text: faster-whisper {config.voice.stt_model} on {config.voice.stt_device}")
    if config.secrets.anthropic_api_key:
        console.print("[green]Anthropic API key found.[/]")
    else:
        console.print("[yellow]No ANTHROPIC_API_KEY yet - copy .env.example to .env and add it.[/]")
    console.print(f"Ready, {config.assistant.user_title}.")


if __name__ == "__main__":
    main()
