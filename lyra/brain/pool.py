"""A few Agents side by side, so listen mode can work on several requests at once.

One Agent is one Claude session and does one thing at a time. The pool hands out
an idle one, starts another (up to ``size``) when all are busy, and otherwise
waits for one to come free. The most recently used one is handed out first, so
back-to-back requests mostly land on the same session and keep its context.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Protocol


class Brain(Protocol):
    def ask(self, text: str) -> AsyncIterator[str]: ...

    async def interrupt(self) -> None: ...


class BrainPool:
    def __init__(
        self,
        first: Brain,
        make: Callable[[], Awaitable[Brain]] | None = None,
        size: int = 1,
    ) -> None:
        self.size = max(1, size) if make else 1
        self._make = make
        self._idle: list[Brain] = [first]
        self.busy: list[Brain] = []
        self._count = 1  # created or being created
        self._cond = asyncio.Condition()

    @property
    def started(self) -> int:
        return len(self._idle) + len(self.busy)

    async def acquire(self) -> Brain:
        async with self._cond:
            while True:
                if self._idle:
                    brain = self._idle.pop()  # most recently used
                    self.busy.append(brain)
                    return brain
                if self._make is not None and self._count < self.size:
                    self._count += 1
                    break
                await self._cond.wait()
        try:
            brain = await self._make()
        except BaseException:
            async with self._cond:
                self._count -= 1
                self._cond.notify()
            raise
        async with self._cond:
            self.busy.append(brain)
        return brain

    async def release(self, brain: Brain) -> None:
        async with self._cond:
            with contextlib.suppress(ValueError):
                self.busy.remove(brain)
            self._idle.append(brain)
            self._cond.notify()

    @contextlib.asynccontextmanager
    async def use(self) -> AsyncIterator[Brain]:
        brain = await self.acquire()
        try:
            yield brain
        finally:
            await self.release(brain)

    async def warm(self, n: int = 1) -> None:
        """Start up to ``n`` more sessions ahead of time (they take a few seconds)."""
        for _ in range(n):
            async with self._cond:
                if self._make is None or self._count >= self.size:
                    return
                self._count += 1
            try:
                brain = await self._make()
            except Exception:  # noqa: BLE001  a later acquire() will try again and report it
                async with self._cond:
                    self._count -= 1
                return
            async with self._cond:
                self._idle.insert(0, brain)  # behind the warm one
                self._cond.notify()

    async def interrupt_all(self) -> None:
        for brain in list(self.busy):
            with contextlib.suppress(Exception):
                await brain.interrupt()
