import asyncio

import pytest

from lyra import main as entry
from lyra.brain.registry import REGISTRY
from lyra.chat import is_yes, make_confirm


@pytest.mark.parametrize("reply", ["y", "yes", " Yes ", "OK", "do it"])
def test_yes_replies(reply):
    assert is_yes(reply)


@pytest.mark.parametrize("reply", ["", "n", "no", "nope", "maybe", "yes please no"])
def test_anything_else_is_no(reply):
    assert not is_yes(reply)


class FakeConsole:
    def __init__(self, reply: str):
        self.reply = reply
        self.printed: list[str] = []

    def print(self, text: str) -> None:
        self.printed.append(text)

    def input(self, prompt: str) -> str:
        return self.reply


def test_confirm_reads_back_tool_and_args():
    console = FakeConsole("yes")
    confirm = make_confirm(console)
    assert asyncio.run(confirm(REGISTRY.get("open_app"), {"name": "notepad"})) is True
    assert "open_app" in console.printed[0]
    assert '"notepad"' in console.printed[0]


def test_confirm_declines():
    confirm = make_confirm(FakeConsole("no"))
    assert asyncio.run(confirm(REGISTRY.get("open_app"), {"name": "x"})) is False


def test_no_command_runs_health_check(capsys):
    entry.main([])
    assert "is online" in capsys.readouterr().out


def test_chat_command_dispatches(monkeypatch):
    seen = []

    async def fake_chat(config, console):
        seen.append(config.assistant.name)

    monkeypatch.setattr("lyra.chat.chat", fake_chat)
    entry.main(["chat"])
    assert seen == ["Lyra"]


def test_ctrl_c_exits_quietly(monkeypatch, capsys):
    async def interrupted(config, console):
        raise KeyboardInterrupt

    monkeypatch.setattr("lyra.chat.chat", interrupted)
    entry.main(["chat"])
    assert "Bye, Boss." in capsys.readouterr().out
