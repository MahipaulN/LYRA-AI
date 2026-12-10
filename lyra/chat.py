"""Terminal chat with Lyra (``uv run lyra chat``). Voice replaces this from Day 8."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Protocol

from rich.console import Console

from lyra.brain.agent import Agent
from lyra.brain.registry import ToolSpec
from lyra.config import Config

EXIT_WORDS = {"exit", "quit", "bye", "/exit", "/quit"}
HELP = "Type a request. /smart = Sonnet, /fast = Haiku, /mute /unmute = voice, exit = quit."


class Speaker(Protocol):
    def speak(self, text: str) -> bool: ...

    def stop(self) -> None: ...


def make_speaker(config: Config, console: Console) -> Speaker | None:
    """Piper voice for replies, or None if speaking is off or the voice can't load."""
    if not config.voice.speak_replies:
        return None
    try:
        from lyra.voice.tts import PiperTTS

        return PiperTTS.from_config(config.voice).load()
    except Exception as e:  # noqa: BLE001  any failure (offline, no device) -> text only
        console.print(f"[yellow]Voice off ({e}). Replies will be text only.[/]")
        return None


async def say(speaker: Speaker | None, text: str, console: Console) -> None:
    if speaker is None:
        return
    try:
        await asyncio.to_thread(speaker.speak, text)
    except asyncio.CancelledError:  # Ctrl+C: don't keep talking in the background
        speaker.stop()
        raise
    except Exception as e:  # noqa: BLE001  e.g. audio device unplugged mid-chat
        console.print(f"[yellow](couldn't speak: {e})[/]")


def is_yes(reply: str) -> bool:
    return reply.strip().lower() in {"y", "yes", "yeah", "yep", "sure", "ok", "okay", "go", "do it"}


def make_confirm(console: Console):
    async def confirm(spec: ToolSpec, arguments: dict[str, Any]) -> bool:
        args = json.dumps(arguments, ensure_ascii=False)
        console.print(f"[yellow]Lyra wants to run[/] [bold]{spec.name}[/] {args}")
        reply = await asyncio.to_thread(console.input, "[yellow]Go ahead? (yes/no) [/]")
        return is_yes(reply)

    return confirm


async def chat(
    config: Config, console: Console | None = None, speaker: Speaker | None = None
) -> None:
    console = console or Console()
    name = config.assistant.name
    if speaker is None:
        speaker = await asyncio.to_thread(make_speaker, config, console)
    muted = False
    console.print(f"[bold magenta]{name}[/] chat. {HELP}")
    async with Agent(config, confirm=make_confirm(console)) as agent:
        while True:
            try:
                text = (await asyncio.to_thread(console.input, "[bold cyan]you> [/]")).strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not text:
                continue
            if text.lower() in EXIT_WORDS:
                break
            if text in ("/smart", "/fast"):
                model = await agent.use_smart(text == "/smart")
                console.print(f"[dim]model: {model}[/]")
                continue
            if text == "/help":
                console.print(HELP)
                continue
            if text in ("/mute", "/unmute"):
                muted = text == "/mute"
                console.print(f"[dim]voice {'off' if muted else 'on'}[/]")
                continue
            async for reply in agent.ask(text):
                console.print(f"[bold magenta]{name.lower()}>[/] {reply}")
                if not muted:
                    await say(speaker, reply, console)
    console.print(f"Bye, {config.assistant.user_title}.")
