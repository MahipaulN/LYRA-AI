import asyncio
import os
from typing import Literal

import pytest

from lyra.brain import agent
from lyra.brain.registry import Risk, ToolRegistry
from lyra.config import load_config


@pytest.fixture
def reg() -> ToolRegistry:
    r = ToolRegistry()

    @r.tool
    def echo(text: str) -> str:
        """Echo text back.

        Args:
            text: What to say.
        """
        return text

    @r.tool
    def nothing() -> None:
        """Do nothing."""

    @r.tool
    def broken() -> str:
        """Always fails."""
        raise OSError("disk on fire")

    @r.tool(risk="confirm")
    def power(action: Literal["shutdown", "restart"]) -> str:
        """Shut down or restart the PC."""
        return f"{action} scheduled"

    @r.tool(risk=Risk.BLOCKED)
    def pay(amount: float) -> str:
        """Pay for an order."""
        return "paid"

    return r


def run(coro):
    return asyncio.run(coro)


def text(result: dict) -> str:
    return result["content"][0]["text"]


def answer(value: bool):
    asked = []

    async def confirm(spec, arguments):
        asked.append((spec.name, arguments))
        return value

    return confirm, asked


def test_safe_tool_result(reg):
    out = run(agent.run_tool(reg, "echo", {"text": "hi"}, agent.deny_all))
    assert text(out) == "hi"
    assert "is_error" not in out


def test_none_result_says_done(reg):
    assert text(run(agent.run_tool(reg, "nothing", {}, agent.deny_all))) == "Done."


def test_confirm_tool_asks_and_runs_on_yes(reg):
    confirm, asked = answer(True)
    out = run(agent.run_tool(reg, "power", {"action": "restart"}, confirm))
    assert asked == [("power", {"action": "restart"})]
    assert text(out) == "restart scheduled"


def test_confirm_tool_declined(reg):
    confirm, asked = answer(False)
    out = run(agent.run_tool(reg, "power", {"action": "shutdown"}, confirm))
    assert asked
    assert out["is_error"] is True
    assert "not run" in text(out)


def test_blocked_tool_never_asks(reg):
    confirm, asked = answer(True)
    out = run(agent.run_tool(reg, "pay", {"amount": 5}, confirm))
    assert asked == []
    assert out["is_error"] is True


def test_errors_become_tool_errors(reg):
    assert run(agent.run_tool(reg, "echo", {}, agent.deny_all))["is_error"] is True
    assert run(agent.run_tool(reg, "teleport", {}, agent.deny_all))["is_error"] is True
    out = run(agent.run_tool(reg, "broken", {}, agent.deny_all))
    assert out["is_error"] is True
    assert "disk on fire" in text(out)


def test_sdk_tools_mirror_registry(reg):
    tools = {t.name: t for t in agent.build_sdk_tools(reg, agent.deny_all)}
    assert set(tools) == {"echo", "nothing", "broken", "power", "pay"}
    assert tools["echo"].input_schema == reg.get("echo").input_schema
    assert text(run(tools["echo"].handler({"text": "yo"}))) == "yo"


def test_options_lock_down_claude_code(reg):
    config = load_config()
    opts = agent.build_options(config, reg, agent.deny_all)
    assert opts.tools == []
    assert opts.setting_sources == []
    assert opts.strict_mcp_config is True  # no claude.ai connectors
    assert opts.model == config.models.fast
    assert set(opts.mcp_servers) == {"lyra"}
    assert "mcp__lyra__echo" in opts.allowed_tools
    assert config.assistant.user_title in opts.system_prompt


def test_system_prompt_knows_today():
    from datetime import date

    assert f"{date.today():%d %B %Y}" in agent.system_prompt(load_config())


def test_agent_limits_file_tools_to_allowed_folders(reg, tmp_path):
    from lyra.tools import files

    config = load_config()
    config.safety.allowed_folders = [str(tmp_path)]
    try:
        agent.Agent(config, reg)
        assert files.allowed_folders() == [tmp_path.resolve()]
    finally:
        files._allowed = None


def test_agent_applies_config_confirm_overrides(reg):
    config = load_config()
    config.safety.confirm_tools = ["echo"]
    agent.Agent(config, registry=reg)
    assert reg.get("echo").risk is Risk.CONFIRM


def test_default_registry_has_open_app():
    assert "open_app" in agent.REGISTRY


def test_ensure_pro_login_removes_api_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    assert agent.ensure_pro_login() is True
    assert agent.ensure_pro_login() is False
    assert "ANTHROPIC_API_KEY" not in os.environ


# --- streaming replies sentence by sentence ---------------------------------------

from claude_agent_sdk import AssistantMessage, StreamEvent, TextBlock


def delta(text: str) -> StreamEvent:
    return StreamEvent(
        uuid="u",
        session_id="s",
        event={"type": "content_block_delta", "delta": {"type": "text_delta", "text": text}},
    )


def stop_event() -> StreamEvent:
    return StreamEvent(uuid="u", session_id="s", event={"type": "content_block_stop"})


def assistant(text: str) -> AssistantMessage:
    return AssistantMessage(content=[TextBlock(text)], model="m")


def test_pop_sentences_keeps_partial_tail():
    done, rest = agent.pop_sentences("Notepad is open, Boss. Chrome is next. And then")
    assert done == ["Notepad is open, Boss.", "Chrome is next."]
    assert rest == "And then"


def test_pop_sentences_ignores_decimals_and_short_fragments():
    done, rest = agent.pop_sentences("It is 2.5 degrees. Hi. Mr. Smith called today. ")
    assert done == ["It is 2.5 degrees.", "Hi. Mr. Smith called today."]
    assert rest == ""


def test_sentence_stream_yields_each_sentence_once():
    s = agent.SentenceStream()
    out = []
    for piece in ["The moon gr", "ew lonely. One ", "evening it sang", " to the sea."]:
        out += s.feed(delta(piece))
    out += s.feed(stop_event())
    out += s.feed(assistant("The moon grew lonely. One evening it sang to the sea."))
    assert out == ["The moon grew lonely.", "One evening it sang to the sea."]


def test_sentence_stream_falls_back_to_full_message():
    s = agent.SentenceStream()
    assert s.feed(assistant("Notepad is open, Boss.")) == ["Notepad is open, Boss."]


def test_options_stream_and_skip_thinking(reg):
    opts = agent.build_options(load_config(), reg, agent.deny_all)
    assert opts.include_partial_messages is True
    assert opts.thinking == {"type": "disabled"}
