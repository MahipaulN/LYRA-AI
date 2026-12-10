"""The voice loop: "Lyra" -> "Yes, Boss?" -> request -> spoken answer (``uv run lyra voice``).

Two halves:

- **The ear** (a thread): owns the microphone and runs ``WakeListener`` forever,
  posting events to the brain. It keeps listening while Lyra talks, which is
  what makes barge-in work.
- **The brain** (``VoiceAssistant``, asyncio): reacts to those events, runs one
  Agent turn at a time and speaks the replies.

Barge-in: the moment the wake-word detector fires, the brain cuts Lyra's speech.
Once Whisper confirms "Lyra", the running turn is interrupted; "Lyra, stop" ends
there, "Lyra, <something else>" starts the new request. If Whisper says it wasn't
"Lyra" after all, she repeats the sentence that was cut and carries on.

All models load once at start-up and one Agent stays connected, so a request only
costs end-of-speech + Whisper (~0.25 s) + the model + the first sentence of speech.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np
from rich.console import Console

from lyra.ui.status import NullUi, Status, UiSink
from lyra.voice.latency import LatencyLog, TurnTiming
from lyra.voice.wake_listener import Heard, Wake, WakeListener
from lyra.voice.wakeword import STOP_PHRASES, is_stop_command  # noqa: F401  re-exported

if TYPE_CHECKING:
    from lyra.config import Config

# --- events from the ear ---------------------------------------------------------


@dataclass
class Triggered:
    """The detector fired; not confirmed yet."""


@dataclass
class Rejected:
    """The detector fired but Whisper heard something else."""

    heard: str


@dataclass
class Woke:
    wake: Wake


@dataclass
class HeardRequest:
    heard: Heard


@dataclass
class EarClosed:
    error: str | None = None


@dataclass
class Command:
    """From the tray / hotkeys / terminal: "stop", "pause" (value: bool) or "quit"."""

    kind: str
    value: object = None


Event = Triggered | Rejected | Woke | HeardRequest | EarClosed | Command


def ear_loop(
    listener: WakeListener,
    blocks: Iterator[np.ndarray],
    post: Callable[[Event], None],
    prompt_done: threading.Event,
    stop: threading.Event,
    is_speaking: Callable[[], bool] | None = None,
    paused: Callable[[], bool] | None = None,
    push_to_talk: threading.Event | None = None,
) -> None:
    """Runs in its own thread until ``stop`` is set or the mic stream ends."""
    error = None
    try:
        while not stop.is_set():
            wake = listener.wait_for_wake(
                blocks,
                on_trigger=lambda: post(Triggered()),
                stop=stop,
                on_reject=lambda text: post(Rejected(text)),
                is_speaking=is_speaking,
                paused=paused,
                push_to_talk=push_to_talk,
            )
            if wake is None:
                break
            prompt_done.clear()  # before the brain hears about it
            post(Woke(wake))
            if not wake.request:
                # Don't record Lyra's own "Yes, Boss?" as the request.
                listener.skip_until(blocks, prompt_done, timeout=5.0)
                if stop.is_set():
                    break
                post(HeardRequest(listener.listen_request(blocks)))
    except Exception as e:  # noqa: BLE001  mic unplugged etc.: tell the brain, don't hang
        error = str(e)
    finally:
        close = getattr(blocks, "close", None)
        if close:
            close()
        post(EarClosed(error))


# --- the brain -------------------------------------------------------------------


class Speaker(Protocol):
    @property
    def epoch(self) -> int: ...

    def speak(self, text: str, epoch: int | None = None) -> bool: ...

    def stop(self) -> None: ...


class Brain(Protocol):
    def ask(self, text: str) -> AsyncIterator[str]: ...

    async def interrupt(self) -> None: ...


class VoiceAssistant:
    def __init__(
        self,
        brain: Brain,
        speaker: Speaker,
        config: Config,
        console: Console | None = None,
        prompt_done: threading.Event | None = None,
        ui: UiSink | None = None,
        chime: Callable[[], None] | None = None,
        latency: LatencyLog | None = None,
    ) -> None:
        self.brain = brain
        self.chime = chime or (lambda: None)
        self.latency = latency or LatencyLog(None)
        self._next_source = "follow_up"  # what the next HeardRequest came from
        self.ui = ui or NullUi()
        self.paused = False  # wake word off (tray); read by the ear thread
        self.speaker = speaker
        self.config = config
        self.console = console or Console()
        self.prompt_done = prompt_done or threading.Event()
        self._turn: asyncio.Task[None] | None = None
        self._verdict: asyncio.Future[bool] | None = None  # after a trigger: real wake?
        self.spoken: list[str] = []  # everything said, for logs and tests
        self.requests: list[str] = []  # every request handed to the brain
        self.speaking = False  # read by the ear thread (barge-in checks before cutting)

    @property
    def busy(self) -> bool:
        return self._turn is not None and not self._turn.done()

    async def speak(self, text: str) -> bool:
        epoch = self.speaker.epoch  # a stop() from now on cancels this
        self.spoken.append(text)
        self.speaking = True
        self.ui.set_status(Status.SPEAKING)
        try:
            return await asyncio.to_thread(self.speaker.speak, text, epoch)
        finally:
            self.speaking = False

    def idle(self) -> None:
        self.ui.set_status(Status.PAUSED if self.paused else Status.IDLE)

    async def run(self, events: asyncio.Queue[Event]) -> str | None:
        """Handle events until the ear closes or "quit". Returns the ear's error, if any."""
        self.idle()
        try:
            while True:
                event = await events.get()
                if isinstance(event, EarClosed):
                    return event.error
                if isinstance(event, Command) and event.kind == "quit":
                    return None
                await self.handle(event)
        finally:
            await self.cancel_turn()

    async def handle(self, event: Event) -> None:
        if isinstance(event, Triggered):
            self.speaker.stop()  # barge-in: cut speech now, ask questions later
            if self._verdict is None or self._verdict.done():
                self._verdict = asyncio.get_running_loop().create_future()
        elif isinstance(event, Rejected):
            self._settle(False)  # false alarm: the cut sentence is said again
        elif isinstance(event, Woke):
            self._settle(True)
            await self.on_wake(event.wake)
        elif isinstance(event, HeardRequest):
            await self.on_heard(event.heard)
        elif isinstance(event, Command):
            await self.on_command(event)

    async def on_command(self, command: Command) -> None:
        if command.kind == "type":
            text = str(command.value or "").strip()
            if not text:
                return
            if self.busy:
                await self.cancel_turn()
            if is_stop_command(text):
                self.idle()
                return
            self.start_turn(text, time.perf_counter(), 0.0, "typed")
        elif command.kind == "stop":
            await self.cancel_turn()
            self.idle()
        elif command.kind == "pause":
            self.paused = bool(command.value)
            if not self.busy:
                self.idle()

    async def on_wake(self, wake: Wake) -> None:
        title = self.config.assistant.user_title
        self.console.print(f"[dim]heard: {wake.heard}[/]")
        if self.busy:
            await self.cancel_turn()
        if wake.push_to_talk:
            self._next_source = "push_to_talk"
            self.chime()  # quicker than "Yes, Boss?"
            self.prompt_done.set()
            self.ui.set_status(Status.LISTENING)
            return
        self._next_source = "follow_up"
        if not wake.request:
            try:
                await self.speak(f"Yes, {title}?")
            finally:
                self.prompt_done.set()  # the ear may record the request now
                self.ui.set_status(Status.LISTENING)
            return
        if is_stop_command(wake.request):
            self.console.print("[yellow](stopped)[/]")
            self.ui.add_line("info", "Stopped.")
            self.idle()
            return
        self.start_turn(wake.request, wake.speech_end, wake.stt_seconds, "wake")

    async def on_heard(self, heard: Heard) -> None:
        if not heard.text:
            self.console.print("[dim](didn't hear a request)[/]")
            self.idle()
            return
        self.console.print(f"[dim]heard: {heard.text}[/]")
        if is_stop_command(heard.text):
            self.idle()
            return
        self.start_turn(heard.text, heard.speech_end, heard.stt_seconds, self._next_source)

    def _settle(self, real_wake: bool) -> None:
        if self._verdict is not None and not self._verdict.done():
            self._verdict.set_result(real_wake)

    async def _was_false_alarm(self) -> bool:
        """After speech was cut: wait for Whisper's verdict. True = carry on talking."""
        verdict = self._verdict
        if verdict is None:
            return False
        try:
            real = await asyncio.wait_for(asyncio.shield(verdict), timeout=20.0)
        except TimeoutError:
            return False
        return not real

    def start_turn(
        self, text: str, speech_end: float, stt_seconds: float, source: str = "wake"
    ) -> None:
        self.console.print(f"[bold cyan]you>[/] {text}")
        self.ui.add_line("you", text)
        self.ui.set_status(Status.THINKING)
        self.requests.append(text)
        timing = TurnTiming(source, text, stt_seconds)
        self._turn = asyncio.create_task(self._run_turn(text, speech_end, timing))

    async def _run_turn(self, text: str, speech_end: float, timing: TurnTiming) -> None:
        name = self.config.assistant.name.lower()
        first = True
        silenced = False  # cut off by a real wake / stop: say nothing more this turn
        try:
            async for reply in self.brain.ask(text):
                # Keep reading the stream to its end even when silenced, so nothing from
                # this turn is left queued for the next request.
                if silenced:
                    continue
                if timing.first_reply_s is None:
                    timing.first_reply_s = time.perf_counter() - speech_end
                self.console.print(f"[bold magenta]{name}>[/] {reply}")
                self.ui.add_line("lyra", reply)
                said = await self.speak(reply)
                if first:
                    first = False
                    started = getattr(self.speaker, "last_audio_start", None)
                    if isinstance(started, float) and started >= speech_end:
                        timing.first_audio_s = started - speech_end
                    self.console.print(
                        f"[dim]latency: speech-to-text {timing.stt_s:.2f} s, first reply "
                        f"{timing.first_reply_s:.2f} s"
                        + (
                            f", voice {timing.first_audio_s:.2f} s"
                            if timing.first_audio_s is not None
                            else ""
                        )
                        + " after you stopped[/]"
                    )
                if not said:
                    if await self._was_false_alarm():
                        await self.speak(reply)  # cut off by a false trigger: say it again
                    else:
                        silenced = True
                if not silenced:
                    self.ui.set_status(Status.THINKING)  # more may be coming
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001  keep listening even if a turn blows up
            self.console.print(f"[red]turn failed: {e}[/]")
            self.ui.add_line("info", f"Something went wrong: {e}")
        finally:
            timing.total_s = time.perf_counter() - speech_end
            self.latency.write(timing)
            if self._turn is asyncio.current_task() or self._turn is None:
                self.idle()

    async def cancel_turn(self) -> None:
        """Stop talking and stop the running task ("Lyra, stop" / a new request)."""
        self.speaker.stop()
        self._settle(True)  # a turn waiting on a verdict must not repeat itself
        turn, self._turn = self._turn, None
        if turn is None or turn.done():
            return
        with contextlib.suppress(Exception):
            await self.brain.interrupt()
        try:
            await asyncio.wait_for(asyncio.shield(turn), timeout=5.0)
        except (TimeoutError, asyncio.CancelledError, Exception):  # noqa: BLE001
            turn.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await turn


# --- wiring ------------------------------------------------------------------------


class TerminalInput:
    """Owns the terminal's stdin in voice mode.

    A typed line answers a pending yes/no confirmation if there is one; otherwise
    it becomes a typed request (``Command("type")``). One reader for both, so a
    "yes" is never taken as a new request.
    """

    def __init__(self, post: Callable[[Event], None], loop: asyncio.AbstractEventLoop) -> None:
        self.post = post
        self.loop = loop
        self._pending: asyncio.Future[str] | None = None
        self.thread = threading.Thread(target=self._read, name="lyra-stdin", daemon=True)

    def start(self) -> TerminalInput:
        self.thread.start()
        return self

    def _read(self) -> None:
        import sys

        for line in sys.stdin:
            self.loop.call_soon_threadsafe(self.handle, line.rstrip("\r\n"))

    def handle(self, line: str) -> None:  # event-loop thread
        pending, self._pending = self._pending, None
        if pending is not None and not pending.done():
            pending.set_result(line)
        elif line.strip():
            self.post(Command("type", line.strip()))

    async def ask(self, console: Console, question: str, timeout: float = 60.0) -> str:
        console.print(question, end=" ")
        self._pending = self.loop.create_future()
        try:
            return await asyncio.wait_for(self._pending, timeout)
        except TimeoutError:
            console.print("[dim](no answer; not done)[/]")
            return ""

    def confirm_fn(self, console: Console):
        """Agent confirm callback that reads the answer through this reader."""
        import json

        from lyra.chat import is_yes

        async def confirm(spec, arguments) -> bool:
            args = json.dumps(arguments, ensure_ascii=False)
            console.print(f"[yellow]Lyra wants to run[/] [bold]{spec.name}[/] {args}")
            return is_yes(await self.ask(console, "[yellow]Go ahead? (yes/no)[/]"))

        return confirm


async def run_voice(
    config: Config,
    console: Console | None = None,
    ui: UiSink | None = None,
    on_ready: Callable[[Callable[[Event], None]], None] | None = None,
) -> None:
    """Load everything, connect the Agent, start the ear, and serve until Ctrl+C / quit.

    ``ui`` gets status and transcript updates; ``on_ready`` receives a thread-safe
    ``post`` for sending ``Command`` events (tray, hotkeys) once everything is up.
    """
    import sys

    from lyra.brain.agent import Agent, deny_all
    from lyra.ui.hotkeys import Hotkeys
    from lyra.voice.stt import Microphone, WhisperSTT
    from lyra.voice.tts import PiperTTS, chime
    from lyra.voice.vad import SileroVAD
    from lyra.voice.wakeword import WakeWordDetector

    console = console or Console()
    voice = config.voice
    console.print("Loading voice, speech-to-text, VAD and wake word...")
    detector = WakeWordDetector.from_config(voice)  # fails fast if not trained yet
    tts, stt = await asyncio.gather(
        asyncio.to_thread(lambda: PiperTTS.from_config(voice).load()),
        asyncio.to_thread(lambda: WhisperSTT.from_config(voice).load()),
    )
    listener = WakeListener(detector, SileroVAD(), stt, voice)
    from lyra.tools.apps import warm_up

    threading.Thread(target=warm_up, name="lyra-warm-apps", daemon=True).start()

    loop = asyncio.get_running_loop()
    events: asyncio.Queue[Event] = asyncio.Queue()

    def post(event: Event) -> None:
        loop.call_soon_threadsafe(events.put_nowait, event)

    terminal = TerminalInput(post, loop) if config.ui.typed_input and sys.stdin.isatty() else None
    confirm = terminal.confirm_fn(console) if terminal else deny_all
    async with Agent(config, confirm=confirm) as agent:
        prompt_done, stop, ptt = threading.Event(), threading.Event(), threading.Event()
        assistant = VoiceAssistant(
            agent,
            tts,
            config,
            console,
            prompt_done,
            ui,
            chime=chime,
            latency=LatencyLog(config.ui.latency_log),
        )

        ear = threading.Thread(
            target=ear_loop,
            args=(
                listener,
                Microphone().blocks(),
                post,
                prompt_done,
                stop,
                lambda: assistant.speaking,
                lambda: assistant.paused,
                ptt,
            ),
            name="lyra-ear",
            daemon=True,
        )
        ear.start()
        hotkeys = Hotkeys(
            {
                config.ui.push_to_talk: ptt.set,
                config.ui.stop_hotkey: lambda: post(Command("stop")),
            }
        ).start()
        if terminal:
            terminal.start()
        title = config.assistant.user_title
        console.print(
            f"[bold magenta]{config.assistant.name}[/] is listening on {stt.device}. "
            f"Say [bold]Lyra[/] or press [bold]{config.ui.push_to_talk}[/]; "
            f"[bold]{config.ui.stop_hotkey}[/] or 'Lyra, stop' interrupts her."
            + (" You can also type a request here and press Enter." if terminal else "")
            + " Ctrl+C quits."
        )
        if on_ready:
            on_ready(post)
        await assistant.speak(f"Online, {title}.")
        try:
            error = await assistant.run(events)
            if error:
                console.print(f"[red]Microphone stopped: {error}[/]")
        finally:
            stop.set()
            hotkeys.stop()
            tts.stop()
            await asyncio.to_thread(ear.join, 2.0)
