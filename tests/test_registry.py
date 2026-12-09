import asyncio
from typing import Literal

import pytest

from lyra.brain.registry import (
    ConfirmationRequiredError,
    Risk,
    ToolArgumentError,
    ToolBlockedError,
    ToolError,
    ToolNotFoundError,
    ToolRegistry,
)


@pytest.fixture
def reg() -> ToolRegistry:
    r = ToolRegistry()

    @r.tool
    def open_app(name: str, maximized: bool = False) -> str:
        """Open a desktop application by name.

        Args:
            name: App name as the user said it, e.g. "spotify".
            maximized: Start the window maximized.
        """
        return f"opened {name}{' maximized' if maximized else ''}"

    @r.tool(risk="confirm")
    def power(action: Literal["shutdown", "restart"]) -> str:
        """Shut down or restart the PC.

        Args:
            action: What to do.
        """
        return action

    @r.tool(risk=Risk.BLOCKED)
    def pay(amount: float) -> str:
        """Pay for an order."""
        return "paid"

    @r.tool
    async def wait_and_echo(text: str) -> str:
        """Echo text back after a tick."""
        await asyncio.sleep(0)
        return text

    return r


def run(coro):
    return asyncio.run(coro)


def test_schema_from_hints_and_docstring(reg):
    spec = reg.get("open_app")
    assert spec.description == "Open a desktop application by name."
    schema = spec.input_schema
    assert schema["type"] == "object"
    assert schema["required"] == ["name"]
    assert schema["properties"]["name"] == {
        "type": "string",
        "description": 'App name as the user said it, e.g. "spotify".',
    }
    assert schema["properties"]["maximized"]["default"] is False
    assert "title" not in schema


def test_literal_becomes_enum(reg):
    prop = reg.get("power").input_schema["properties"]["action"]
    assert prop["enum"] == ["shutdown", "restart"]


def test_to_api_shape(reg):
    defs = {d["name"]: d for d in reg.to_api()}
    assert set(defs) == {"open_app", "power", "pay", "wait_and_echo"}
    assert set(defs["open_app"]) == {"name", "description", "input_schema"}


def test_safe_tool_runs(reg):
    assert run(reg.call("open_app", {"name": "spotify"})) == "opened spotify"
    assert run(reg.call("open_app", {"name": "code", "maximized": True})) == "opened code maximized"


def test_async_tool_runs(reg):
    assert run(reg.call("wait_and_echo", {"text": "hi"})) == "hi"


def test_confirm_tool_needs_approval(reg):
    with pytest.raises(ConfirmationRequiredError) as exc:
        run(reg.call("power", {"action": "restart"}))
    assert exc.value.arguments == {"action": "restart"}
    assert run(reg.call("power", {"action": "restart"}, approved=True)) == "restart"


def test_blocked_tool_never_runs(reg):
    with pytest.raises(ToolBlockedError):
        run(reg.call("pay", {"amount": 1}, approved=True))


def test_bad_arguments_rejected(reg):
    with pytest.raises(ToolArgumentError):
        run(reg.call("open_app", {}))
    with pytest.raises(ToolArgumentError):
        run(reg.call("power", {"action": "explode"}, approved=True))


def test_unknown_tool(reg):
    with pytest.raises(ToolNotFoundError):
        run(reg.call("teleport"))


def test_config_overrides_raise_risk_only(reg):
    reg.apply_confirm_overrides(["open_app", "pay", "missing"])
    assert reg.get("open_app").risk is Risk.CONFIRM
    assert reg.get("pay").risk is Risk.BLOCKED


def test_duplicate_and_undocumented_rejected(reg):
    with pytest.raises(ToolError):
        reg.register(lambda: None, name="open_app", description="dup")

    def nodoc(x: int) -> int:
        return x

    with pytest.raises(ToolError):
        reg.register(nodoc)


def test_varargs_rejected():
    r = ToolRegistry()

    def spread(*items: str) -> None:
        """Takes anything."""

    with pytest.raises(ToolError):
        r.register(spread)
