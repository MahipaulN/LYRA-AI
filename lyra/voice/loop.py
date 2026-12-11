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

Listen mode (Ctrl+L on, Ctrl+L off): no wake word. The ear transcribes every
utterance and the brain hands each one to an Agent from a small pool, so several
requests are worked on at once while she keeps listening. Anything that isn't a
request for her gets a silent "SKIP"; her own voice coming back through the mic
is filtered out first (``echo.py``). Replies are spoken one at a time.

All models load once at start-up and one Agent stays connected, so a request only
costs end-of-speech + Whisper (~0.25 s) + the model + the first sentence of speech.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np
from rich.console import Console

from lyra.brain.pool import BrainPool
from lyra.ui.status import NullUi, Status, UiSink
from lyra.voice.echo import EchoMemory, strip_echo, words
from lyra.voice.latency import LatencyLog, TurnTiming
from lyra.voice.wake_listener import Heard, Wake, WakeListener
from lyra.voice.wakeword import (  # noqa: F401  STOP_PHRASES re-exported
    _WAKE_RE,
    STOP_PHRASES,
    is_stop_command,
    match_wake_word,
)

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
class Overheard:
    """Listen mode: one utterance, no wake word."""

    heard: Heard


@dataclass
class EarClosed:
    error: str | None = None


@dataclass
class Command:
    """From the tray / hotkeys / terminal.

    "stop", "pause" (value: bool), "listen" (value: bool, None = toggle), "type"
    (value: the text) or "quit".
    """

    kind: str
    value: object = None


Event = Triggered | Rejected | Woke | HeardRequest | Overheard | EarClosed | Command

# Listen mode hears everything, including talk that isn't for her.
LISTEN_PROMPT = (
    "[Listen mode: your mic heard this without the wake word.] Treat it as said to you "
    "and handle it as usual. Only if it is clearly said to someone else (a phone call, "
    "a person in the room) or is just filler, reply with exactly SKIP and use no tools."
    "\nHeard: {text}"
)
_SKIP = re.compile(r"\W*skip\W*", re.IGNORECASE)


def is_skip(reply: str) -> bool:
    return bool(_SKIP.fullmatch(reply))


ECHO_SCRAP_WORDS = 2  # listen mode, her voice in the mic: this few words left = echo
_GREETINGS = {"hey", "hi", "hello", "ok", "okay", "yo", "oh"}


def strip_leading_name(text: str) -> tuple[bool, str]:
    """ "Lyra, stop" -> (True, "stop"). Only when the name comes first."""
    m = _WAKE_RE.search(text)
    if m is None or not set(words(text[: m.start()])) <= _GREETINGS:
        return False, text
    return True, text[m.end() :].lstrip(" ,.!?;:-").strip()


def ear_loop(
    listener: WakeListener,
    blocks: Iterator[np.ndarray],
    post: Callable[[Event], None],
    prompt_done: threading.Event,
    stop: threading.Event,
    is_speaking: Callable[[], bool] | None = None,
    paused: Callable[[], bool] | None = None,
    push_to_talk: threading.Event | None = None,
    listen_on: threading.Event | None = None,
) -> None:
    """Runs in its own thread until ``stop`` is set or the mic stream ends."""
    error = None
    try:
        while not stop.is_set():
            if listen_on is not None and listen_on.is_set():
                heard = listener.listen_continuous(blocks, listen_on.is_set, stop, is_speaking)
                if heard is not None:
                    post(Overheard(heard))  # and straight back to listening
                elif listen_on.is_set() and not stop.is_set():
                    break  # the mic stream ended
                continue
            wake = listener.wait_for_wake(
                blocks,
                on_trigger=lambda: post(Triggered()),
                stop=stop,
                on_reject=lambda text: post(Rejected(text)),
                is_speaking=is_speaking,
                paused=paused,
                push_to_talk=push_to_talk,
                listen_mode=listen_on,
            )
            if wake is None:
                break
            if wake.listen_mode:
                continue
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
        pool: BrainPool | None = None,
        listen_on: threading.Event | None = None,
    ) -> None:
        self.brain = brain
        self.pool = pool or BrainPool(brain)
        self.listen_on = listen_on or threading.Event()  # read by the ear thread
        self._listen_turns: set[asyncio.Task[None]] = set()
        self._cancelled: set[asyncio.Task[None]] = set()  # stopped: never speak again
        self._background: set[asyncio.Task[None]] = set()
        self._speak_lock = asyncio.Lock()  # parallel turns take turns speaking
        self.echo = EchoMemory()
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
    def listen_mode(self) -> bool:
        return self.listen_on.is_set()

    def _running(self, exclude: asyncio.Task | None = None) -> bool:
        tasks = [self._turn, *self._listen_turns]
        return any(t is not None and t is not exclude and not t.done() for t in tasks)

    @property
    def busy(self) -> bool:
        return self._running()

    async def speak(self, text: str) -> bool:
        epoch = self.speaker.epoch  # a stop() from now on cancels this, queued or not
        async with self._speak_lock:
            if self.speaker.epoch != epoch:
                return False  # stopped while waiting for another reply to finish
            self.spoken.append(text)
            self.echo.add(text)
            self.speaking = True
            self.ui.set_status(Status.SPEAKING)
            try:
                return await asyncio.to_thread(self.speaker.speak, text, epoch)
            finally:
                self.speaking = False

    def idle(self) -> None:
        if self.paused:
            self.ui.set_status(Status.PAUSED)
        elif self.listen_mode:
            self.ui.set_status(Status.LISTENING)
        else:
            self.ui.set_status(Status.IDLE)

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
        elif isinstance(event, Overheard):
            await self.on_overheard(event.heard)
        elif isinstance(event, Command):
            await self.on_command(event)

    async def on_command(self, command: Command) -> None:
        if command.kind == "type":
            text = str(command.value or "").strip()
            if not text:
                return
            if is_stop_command(text):
                await self.cancel_turn()
                self.idle()
                return
            if self.listen_mode:  # runs next to whatever she's already doing
                self.start_parallel_turn(text, time.perf_counter(), 0.0, "typed")
                return
            if self.busy:
                await self.cancel_turn()
            self.start_turn(text, time.perf_counter(), 0.0, "typed")
        elif command.kind == "stop":
            await self.cancel_turn()
            self.idle()
        elif command.kind == "pause":
            self.paused = bool(command.value)
            if not self.busy:
                self.idle()
        elif command.kind == "listen":
            on = not self.listen_mode if command.value is None else bool(command.value)
            self.set_listen_mode(on)

    def set_listen_mode(self, on: bool) -> None:
        """Ctrl+L: hear everything (no wake word) until switched off again."""
        if on == self.listen_mode:
            return
        self.chime()
        if on:
            self.listen_on.set()
            self.console.print("[bold green]Listen mode on[/] [dim](Ctrl+L again to stop)[/]")
            self.ui.add_line("info", "Listening to everything. Ctrl+L to stop.")
            task = asyncio.get_running_loop().create_task(self.pool.warm(1))
            self._background.add(task)  # a second session, ready for parallel requests
            task.add_done_callback(self._background.discard)
        else:
            self.listen_on.clear()  # running tasks finish; Ctrl+Alt+X stops them
            self.console.print("[bold]Listen mode off[/]")
            self.ui.add_line("info", "Listen mode off.")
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

    async def on_overheard(self, heard: Heard) -> None:
        """Listen mode: one utterance. Drop her own echo, act on the rest in parallel."""
        text = heard.text.strip()
        if not text:
            return
        over = " (over my voice)" if heard.while_speaking else ""
        self.console.print(f"[dim]heard{over}: {text}[/]")
        if heard.named or heard.while_speaking:
            # Her voice is in this recording: take her words out first (she never says
            # her own name), then look for "Lyra" in what's left.
            left = strip_echo(text, self.echo.recent())
            match = match_wake_word(left)
            if heard.named or match.matched:  # "Lyra, ..." said over her: barge-in
                self.speaker.stop()
                text = match.rest if match.matched else left
                if not text or is_stop_command(text):
                    self._stopped()
                    return
            else:
                # Scraps of her echo ("why are") are short; with her voice in the mic,
                # a real short request needs her name ("Lyra, open paint").
                if len(left.split()) <= ECHO_SCRAP_WORDS and not is_stop_command(left):
                    self.console.print(f"[dim](my own voice, ignored: {text})[/]")
                    return
                if left != " ".join(words(text)):
                    self.console.print(f"[dim](minus my own voice: {left})[/]")
                    text = left
        else:
            named, rest = strip_leading_name(text)
            if named:  # "Lyra, stop" / "Lyra, open notepad": plainly for her
                text = rest
                if not text:
                    return  # a bare "Lyra": she's already listening
        if is_stop_command(text):
            self._stopped()
            return
        self.start_parallel_turn(text, heard.speech_end, heard.stt_seconds, "listen", True)

    def _stopped(self) -> None:
        self.console.print("[yellow](stopped)[/]")
        self.ui.add_line("info", "Stopped.")
        self.stop_in_background()
        self.idle()

    def start_parallel_turn(
        self,
        text: str,
        speech_end: float,
        stt_seconds: float,
        source: str = "listen",
        overheard: bool = False,
    ) -> None:
        """Start a turn next to the running ones (listen mode); nothing is cancelled."""
        self.console.print(f"[bold cyan]you>[/] {text}")
        self.ui.add_line("you", text)
        self.ui.set_status(Status.THINKING)
        self.requests.append(text)
        timing = TurnTiming(source, text, stt_seconds)
        prompt = (
            LISTEN_PROMPT.format(title=self.config.assistant.user_title, text=text)
            if overheard
            else None
        )
        task = asyncio.create_task(self._run_turn(text, speech_end, timing, prompt))
        self._listen_turns.add(task)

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

    async def _run_turn(
        self, text: str, speech_end: float, timing: TurnTiming, prompt: str | None = None
    ) -> None:
        name = self.config.assistant.name.lower()
        first = True
        silenced = False  # cut off by a real wake / stop: say nothing more this turn
        try:
            async with self.pool.use() as brain:
                async for reply in brain.ask(prompt or text):
                    # Keep reading the stream to its end even when silenced, so nothing
                    # from this turn is left queued for the next request.
                    if silenced or asyncio.current_task() in self._cancelled:
                        continue  # e.g. the interrupted session's "(Something went wrong)"
                    if prompt is not None and is_skip(reply):
                        self.console.print(f"[dim](not for me: {text})[/]")
                        continue
                    first, silenced = await self._say_reply(
                        reply, name, first, speech_end, timing
                    )
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001  keep listening even if a turn blows up
            self.console.print(f"[red]turn failed: {e}[/]")
            self.ui.add_line("info", f"Something went wrong: {e}")
        finally:
            timing.total_s = time.perf_counter() - speech_end
            self.latency.write(timing)
            current = asyncio.current_task()
            self._listen_turns.discard(current)  # type: ignore[arg-type]
            self._cancelled.discard(current)  # type: ignore[arg-type]
            if self._turn is current:
                self._turn = None
            if not self._running(exclude=current):
                self.idle()

    async def _say_reply(
        self, reply: str, name: str, first: bool, speech_end: float, timing: TurnTiming
    ) -> tuple[bool, bool]:
        """Print and speak one sentence. Returns the new (first, silenced)."""
        silenced = False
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
        return first, silenced

    def _detach_turns(self) -> list[asyncio.Task[None]]:
        """Cut speech now and mark every running turn as stopped (it says nothing more)."""
        self.speaker.stop()
        self._settle(True)  # a turn waiting on a verdict must not repeat itself
        turns = [t for t in (self._turn, *self._listen_turns) if t is not None and not t.done()]
        self._turn = None
        self._listen_turns.clear()
        self._cancelled.update(turns)
        return turns

    async def _finish_turns(self, turns: list[asyncio.Task[None]]) -> None:
        """Interrupt the sessions and let the turns drain (or cancel them after 5 s)."""
        if not turns:
            return
        await self.pool.interrupt_all()
        _, pending = await asyncio.wait(turns, timeout=5.0)
        for turn in pending:
            turn.cancel()
        for turn in turns:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await turn

    async def cancel_turn(self) -> None:
        """Stop talking and stop every running task ("Lyra, stop" / a new request)."""
        await self._finish_turns(self._detach_turns())

    def stop_in_background(self) -> None:
        """Listen mode: stop everything without holding up the next event (Ctrl+L, ...)."""
        task = asyncio.get_running_loop().create_task(self._finish_turns(self._detach_turns()))
        self._background.add(task)
        task.add_done_callback(self._background.discard)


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
        self._ask_lock = asyncio.Lock()  # parallel turns ask one question at a time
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
        async with self._ask_lock:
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
    from lyra.ui.hotkeys import CtrlKey, HotkeyError, Hotkeys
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
    from lyra.tools import warm_up

    threading.Thread(target=warm_up, name="lyra-warm-tools", daemon=True).start()

    loop = asyncio.get_running_loop()
    events: asyncio.Queue[Event] = asyncio.Queue()

    def post(event: Event) -> None:
        loop.call_soon_threadsafe(events.put_nowait, event)

    terminal = TerminalInput(post, loop) if config.ui.typed_input and sys.stdin.isatty() else None
    confirm = terminal.confirm_fn(console) if terminal else deny_all
    async with contextlib.AsyncExitStack() as sessions, Agent(config, confirm=confirm) as agent:

        async def new_session() -> Agent:  # listen mode: another request at the same time
            return await sessions.enter_async_context(Agent(config, confirm=confirm))

        pool = BrainPool(agent, new_session, config.ui.listen_parallel)
        prompt_done, stop, ptt = threading.Event(), threading.Event(), threading.Event()
        listen_on = threading.Event()
        assistant = VoiceAssistant(
            agent,
            tts,
            config,
            console,
            prompt_done,
            ui,
            chime=chime,
            latency=LatencyLog(config.ui.latency_log),
            pool=pool,
            listen_on=listen_on,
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
                listen_on,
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
        listen_key = None
        if config.ui.listen_toggle:
            try:
                listen_key = CtrlKey(
                    config.ui.listen_toggle, lambda: post(Command("listen"))
                ).start()
            except HotkeyError as e:
                console.print(f"[red]{e}[/]")
        if terminal:
            terminal.start()
        title = config.assistant.user_title
        console.print(
            f"[bold magenta]{config.assistant.name}[/] is listening on {stt.device}. "
            f"Say [bold]Lyra[/] or press [bold]{config.ui.push_to_talk}[/]; "
            + (
                f"[bold]{config.ui.listen_toggle}[/] turns listen mode on/off "
                "(no wake word, she acts on everything you ask); "
                if listen_key
                else ""
            )
            + 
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
            if listen_key:
                listen_key.stop()
            tts.stop()
            await asyncio.to_thread(ear.join, 2.0)
