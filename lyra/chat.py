"""Terminal chat with Lyra (``uv run lyra chat``). Voice replaces this from Day 8."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from rich.console import Console

from lyra.brain.agent import Agent
from lyra.brain.registry import ToolSpec
from lyra.config import Config

EXIT_WORDS = {"exit", "quit", "bye", "/exit", "/quit"}
HELP = "Type a request. /smart = Sonnet, /fast = Haiku, exit = quit."


def is_yes(reply: str) -> bool:
    return reply.strip().lower() in {"y", "yes", "yeah", "yep", "sure", "ok", "okay", "go", "do it"}


def make_confirm(console: Console):
    async def confirm(spec: ToolSpec, arguments: dict[str, Any]) -> bool:
        args = json.dumps(arguments, ensure_ascii=False)
        console.print(f"[yellow]Lyra wants to run[/] [bold]{spec.name}[/] {args}")
        reply = await asyncio.to_thread(console.input, "[yellow]Go ahead? (yes/no) [/]")
        return is_yes(reply)

    return confirm


async def chat(config: Config, console: Console | None = None) -> None:
    console = console or Console()
    name = config.assistant.name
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
            async for reply in agent.ask(text):
                console.print(f"[bold magenta]{name.lower()}>[/] {reply}")
    console.print(f"Bye, {config.assistant.user_title}.")
