"""Tool registry.

Every capability LYRA has is a plain Python function decorated with ``@tool``.
The decorator reads the type hints and docstring, builds a JSON schema the model
can call, and records a risk level that decides whether LYRA may act straight
away or must ask first.

    @tool
    def open_app(name: str) -> str:
        \"\"\"Open a desktop application by name.

        Args:
            name: App name as the user said it, e.g. "spotify".
        \"\"\"

    @tool(risk="confirm")
    def shutdown_restart(action: Literal["shutdown", "restart"]) -> str: ...
"""

from __future__ import annotations

import asyncio
import inspect
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, get_type_hints

from pydantic import BaseModel, Field, ValidationError, create_model


class Risk(StrEnum):
    SAFE = "safe"  # runs immediately
    CONFIRM = "confirm"  # LYRA reads back the plan and waits for "yes"
    BLOCKED = "blocked"  # never automated; the user does it


class ToolError(Exception):
    """Base class for registry errors."""


class ToolNotFoundError(ToolError):
    pass


class ToolBlockedError(ToolError):
    pass


class ConfirmationRequiredError(ToolError):
    def __init__(self, spec: ToolSpec, arguments: dict[str, Any]):
        self.spec = spec
        self.arguments = arguments
        super().__init__(f"'{spec.name}' needs confirmation before it runs")


class ToolArgumentError(ToolError):
    pass


@dataclass
class ToolSpec:
    name: str
    description: str
    func: Callable[..., Any]
    risk: Risk
    args_model: type[BaseModel]
    input_schema: dict[str, Any] = field(repr=False)

    @property
    def is_async(self) -> bool:
        return inspect.iscoroutinefunction(self.func)

    def to_api(self) -> dict[str, Any]:
        """Tool definition in the shape Claude tool use expects."""
        return {"name": self.name, "description": self.description, "input_schema": self.input_schema}


_ARGS_HEADER = re.compile(r"^\s*(Args|Arguments|Parameters):\s*$")
_ARG_LINE = re.compile(r"^\s+(\w+)(?:\s*\(.*?\))?:\s*(.+)$")
_SECTION = re.compile(r"^\s*[A-Z][A-Za-z ]+:\s*$")


def _parse_docstring(doc: str | None) -> tuple[str, dict[str, str]]:
    """Return (summary, {param: description}) from a Google-style docstring."""
    if not doc:
        return "", {}
    lines = inspect.cleandoc(doc).splitlines()
    summary_lines: list[str] = []
    params: dict[str, str] = {}
    in_args = False
    current: str | None = None
    for line in lines:
        if _ARGS_HEADER.match(line):
            in_args = True
            continue
        if in_args:
            if _SECTION.match(line):
                in_args = False
                continue
            m = _ARG_LINE.match(line)
            if m:
                current = m.group(1)
                params[current] = m.group(2).strip()
            elif current and line.strip():
                params[current] += " " + line.strip()
        elif not params:
            summary_lines.append(line)
    summary = " ".join(" ".join(summary_lines).split())
    return summary, params


def _strip_titles(schema: Any) -> Any:
    """Pydantic adds 'title' everywhere; the model doesn't need it."""
    if isinstance(schema, dict):
        return {k: _strip_titles(v) for k, v in schema.items() if k != "title"}
    if isinstance(schema, list):
        return [_strip_titles(v) for v in schema]
    return schema


def _build_args_model(func: Callable[..., Any], descriptions: dict[str, str]) -> type[BaseModel]:
    signature = inspect.signature(func)
    hints = get_type_hints(func)
    fields: dict[str, Any] = {}
    for pname, param in signature.parameters.items():
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            raise ToolError(f"{func.__name__}: *args/**kwargs are not supported in tools")
        annotation = hints.get(pname, Any)
        default = ... if param.default is inspect.Parameter.empty else param.default
        fields[pname] = (annotation, Field(default, description=descriptions.get(pname)))
    return create_model(f"{func.__name__}_args", **fields)


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(
        self,
        func: Callable[..., Any],
        *,
        name: str | None = None,
        risk: Risk | str = Risk.SAFE,
        description: str | None = None,
    ) -> ToolSpec:
        tool_name = name or func.__name__
        if tool_name in self._tools:
            raise ToolError(f"tool '{tool_name}' is already registered")
        summary, params = _parse_docstring(func.__doc__)
        desc = description or summary
        if not desc:
            raise ToolError(f"tool '{tool_name}' needs a docstring or description")
        args_model = _build_args_model(func, params)
        schema = _strip_titles(args_model.model_json_schema())
        schema.setdefault("properties", {})
        spec = ToolSpec(tool_name, desc, func, Risk(risk), args_model, schema)
        self._tools[tool_name] = spec
        return spec

    def tool(
        self,
        func: Callable[..., Any] | None = None,
        *,
        name: str | None = None,
        risk: Risk | str = Risk.SAFE,
        description: str | None = None,
    ) -> Any:
        """Decorator: ``@registry.tool`` or ``@registry.tool(risk="confirm")``."""

        def wrap(f: Callable[..., Any]) -> Callable[..., Any]:
            self.register(f, name=name, risk=risk, description=description)
            return f

        return wrap(func) if func is not None else wrap

    def get(self, name: str) -> ToolSpec:
        try:
            return self._tools[name]
        except KeyError:
            raise ToolNotFoundError(f"no tool named '{name}'") from None

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def specs(self) -> list[ToolSpec]:
        return list(self._tools.values())

    def to_api(self) -> list[dict[str, Any]]:
        return [spec.to_api() for spec in self._tools.values()]

    def apply_confirm_overrides(self, names: Iterable[str]) -> None:
        """Raise listed tools to CONFIRM (from config.yaml safety.confirm_tools).

        Never lowers a BLOCKED tool.
        """
        for n in names:
            spec = self._tools.get(n)
            if spec and spec.risk is Risk.SAFE:
                spec.risk = Risk.CONFIRM

    def validate(self, name: str, arguments: dict[str, Any] | None) -> dict[str, Any]:
        spec = self.get(name)
        try:
            return spec.args_model(**(arguments or {})).model_dump()
        except ValidationError as e:
            raise ToolArgumentError(f"bad arguments for '{name}': {e.errors(include_url=False)}") from e

    async def call(self, name: str, arguments: dict[str, Any] | None = None, *, approved: bool = False) -> Any:
        """Validate and run a tool, enforcing its risk level."""
        spec = self.get(name)
        if spec.risk is Risk.BLOCKED:
            raise ToolBlockedError(f"'{name}' is blocked; the user must do this themselves")
        args = self.validate(name, arguments)
        if spec.risk is Risk.CONFIRM and not approved:
            raise ConfirmationRequiredError(spec, args)
        if spec.is_async:
            return await spec.func(**args)
        return await asyncio.to_thread(spec.func, **args)


REGISTRY = ToolRegistry()
tool = REGISTRY.tool
