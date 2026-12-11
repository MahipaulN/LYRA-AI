"""Listen mode (Ctrl+L): no wake word, every utterance handled, requests in parallel."""

import asyncio
import threading
import time

import pytest
from pynput.keyboard import Key, KeyCode

from lyra.brain.pool import BrainPool
from lyra.config import Config, VoiceConfig
from lyra.ui.hotkeys import CtrlKey, HotkeyError, parse_ctrl_key
from lyra.ui.status import RecordingUi, Status
from lyra.voice.echo import EchoMemory, strip_echo
from lyra.voice.loop import (
    LISTEN_PROMPT,
    Command,
    EarClosed,
    Overheard,
    VoiceAssistant,
    ear_loop,
    is_skip,
    strip_leading_name,
)
from lyra.voice.vad import EndReason
from lyra.voice.wake_listener import Heard, WakeListener
from tests.test_voice_loop import FakeBrain, FakeSpeaker, QuietConsole, run_events
from tests.test_wake_listener import (
    FIRE,
    SIL,
    SPEECH,
    WAKE_PROMPT,
    FakeDetector,
    FakeStt,
    FakeVad,
    blocks,
)

# --- Ctrl+L -------------------------------------------------------------------------

L = KeyCode(vk=0x4C)


def test_ctrl_l_parses_to_the_l_key_code():
    assert parse_ctrl_key("<ctrl>+l") == 0x4C
    assert parse_ctrl_key("<ctrl>+L") == 0x4C
    for bad in ("l", "<alt>+l", "<ctrl>+<space>", "<ctrl>+ll"):
        with pytest.raises(HotkeyError):
            parse_ctrl_key(bad)


@pytest.mark.parametrize(
    "letter",
    [
        KeyCode(vk=0x4C, char="l"),  # small
        KeyCode(vk=0x4C, char="L"),  # Caps Lock on
        KeyCode(vk=0x4C, char="\x0c"),  # what Windows reports with Ctrl held
        L,
    ],
)
def test_ctrl_l_fires_whatever_the_case(letter):
    fired = []
    key = CtrlKey("<ctrl>+l", lambda: fired.append(1))
    key.on_press(Key.ctrl_l)
    key.on_press(letter)
    assert fired == [1]


def test_ctrl_l_with_shift_or_right_ctrl_also_fires():
    fired = []
    key = CtrlKey("<ctrl>+l", lambda: fired.append(1))
    key.on_press(Key.shift)
    key.on_press(Key.ctrl_r)
    key.on_press(L)
    assert fired == [1]


def test_plain_l_or_other_ctrl_keys_dont_fire():
    fired = []
    key = CtrlKey("<ctrl>+l", lambda: fired.append(1))
    key.on_press(L)  # no Ctrl
    key.on_release(L)
    key.on_press(Key.ctrl_l)
    key.on_press(KeyCode(vk=0x4B, char="k"))  # Ctrl+K
    key.on_release(Key.ctrl_l)
    key.on_press(L)  # Ctrl already let go
    assert fired == []


def test_holding_ctrl_l_fires_once_and_each_press_toggles():
    fired = []
    key = CtrlKey("<ctrl>+l", lambda: fired.append(1))
    key.on_press(Key.ctrl_l)
    for _ in range(5):  # keyboard auto-repeat while held
        key.on_press(L)
    assert fired == [1]
    key.on_release(L)
    key.on_press(L)  # second press, Ctrl still held
    assert fired == [1, 1]


# --- the ear in listen mode ---------------------------------------------------------


def ear(*texts) -> WakeListener:
    return WakeListener(FakeDetector(), FakeVad(), FakeStt(*texts), VoiceConfig(end_silence_ms=320))


def test_listen_continuous_returns_each_utterance_without_a_wake_word():
    listener = ear("open notepad", "what time is it")
    stream = blocks((SIL, 100), (SPEECH, 10), (SIL, 15), (SIL, 50), (SPEECH, 8), (SIL, 15))
    first = listener.listen_continuous(stream, lambda: True)
    second = listener.listen_continuous(stream, lambda: True)
    assert (first.text, second.text) == ("open notepad", "what time is it")
    assert first.reason == EndReason.SILENCE
    assert not first.while_speaking


def test_listen_continuous_waits_through_long_silence():
    listener = ear("hello")
    stream = blocks((SIL, 2000), (SPEECH, 10), (SIL, 15))  # 64 s of nothing first
    assert listener.listen_continuous(stream, lambda: True).text == "hello"


def test_switching_off_with_nothing_said_returns_none():
    listener = ear()
    on = threading.Event()
    on.set()
    count = 0

    def active():
        nonlocal count
        count += 1
        if count > 20:
            on.clear()
        return on.is_set()

    assert listener.listen_continuous(blocks((SIL, 100)), active) is None


def test_switching_off_mid_sentence_still_returns_it():
    listener = ear("set a timer")
    count = 0

    def active():
        nonlocal count
        count += 1
        return count <= 12  # off after 12 blocks of speech, before the user went quiet

    heard = listener.listen_continuous(blocks((SPEECH, 30)), active)
    assert heard.text == "set a timer"


def test_utterance_during_her_speech_is_flagged():
    listener = ear("lyra said this")
    heard = listener.listen_continuous(
        blocks((SPEECH, 10), (SIL, 15)), lambda: True, None, lambda: True
    )
    assert heard.while_speaking


def test_wait_for_wake_hands_over_when_listen_mode_turns_on():
    listener = ear()
    on = threading.Event()
    on.set()
    wake = listener.wait_for_wake(blocks((SIL, 5), (FIRE, 1)), listen_mode=on)
    assert wake.listen_mode


class ListenScript:
    """Listen mode is on; yields the scripted utterances, then the stream ends."""

    def __init__(self, heards, listen_on):
        self.heards = list(heards)
        self.listen_on = listen_on

    def listen_continuous(self, blocks, active, stop=None, is_speaking=None):
        if self.heards:
            return self.heards.pop(0)
        return None  # stream over (mode still on)

    def wait_for_wake(self, *a, **k):
        raise AssertionError("no wake word in listen mode")


def test_ear_posts_every_utterance_back_to_back_in_listen_mode():
    on = threading.Event()
    on.set()
    h = [Heard(t, EndReason.SILENCE, 0.0, 0.1) for t in ("a", "b", "c")]
    posted = []
    ear_loop(
        ListenScript(h, on),
        iter([]),
        posted.append,
        threading.Event(),
        threading.Event(),
        listen_on=on,
    )
    assert [type(e).__name__ for e in posted] == ["Overheard"] * 3 + ["EarClosed"]


# --- echo ---------------------------------------------------------------------------


def test_her_own_sentence_is_removed_entirely():
    said = ["Opening Notepad for you, Boss."]
    assert strip_echo("Opening notepad for you boss", said) == ""


def test_users_words_mixed_with_her_echo_survive():
    said = ["The capital of France is Paris."]
    assert strip_echo("the capital of France is Paris open calculator", said) == "open calculator"


def test_unrelated_speech_is_kept():
    assert strip_echo("Take a screenshot", ["Opening Notepad."]) == "take a screenshot"


def test_echo_memory_forgets_old_sentences():
    memory = EchoMemory(keep_s=0.05)
    memory.add("hello there")
    assert memory.recent() == ["hello there"]
    time.sleep(0.1)
    assert memory.recent() == []


# --- the brain in listen mode ------------------------------------------------------


class PoolBrain(FakeBrain):
    def __init__(self, name, log, replies=("Done.",), delay=0.0):
        super().__init__(replies, delay)
        self.name = name
        self.log = log

    async def ask(self, text):
        self.log.append(("start", self.name, time.monotonic()))
        async for r in super().ask(text):
            yield r
        self.log.append(("end", self.name, time.monotonic()))


def overheard(text: str, while_speaking: bool = False) -> Overheard:
    return Overheard(Heard(text, EndReason.SILENCE, time.perf_counter(), 0.1, while_speaking))


def make_listening(brains, speaker=None, size=None):
    first, *rest = brains
    rest_iter = iter(rest)

    async def make():
        return next(rest_iter)

    pool = BrainPool(first, make if rest else None, size or len(brains))
    on = threading.Event()
    ui = RecordingUi()
    a = VoiceAssistant(
        first, speaker or FakeSpeaker(), Config(), QuietConsole(), ui=ui, pool=pool, listen_on=on
    )
    return a, on, ui


def test_ctrl_l_toggles_listen_mode_with_a_chime():
    chimes = []
    a, on, ui = make_listening([FakeBrain()])
    a.chime = lambda: chimes.append(1)
    asyncio.run(run_events(a, [Command("listen"), 0.02]))
    assert on.is_set()
    assert ui.statuses[-1] == Status.LISTENING
    asyncio.run(run_events(a, [Command("listen")]))
    assert not on.is_set()
    assert ui.statuses[-1] == Status.IDLE
    assert chimes == [1, 1]


def test_overheard_speech_is_asked_with_the_listen_prompt():
    brain = FakeBrain(["Opening Notepad."])
    a, on, _ = make_listening([brain])
    on.set()
    asyncio.run(run_events(a, [overheard("open notepad"), 0.05]))
    assert brain.asked == [LISTEN_PROMPT.format(title="Boss", text="open notepad")]
    assert a.speaker.finished == ["Opening Notepad."]


def test_talk_that_isnt_for_her_gets_no_reply():
    a, on, _ = make_listening([FakeBrain(["SKIP"])])
    on.set()
    asyncio.run(run_events(a, [overheard("yeah I'll call you back later"), 0.05]))
    assert a.speaker.finished == []
    assert a.spoken == []


@pytest.mark.parametrize("text", ["SKIP", "skip.", " SKIP ", "Skip"])
def test_is_skip(text):
    assert is_skip(text)


def test_is_skip_doesnt_eat_real_answers():
    assert not is_skip("Skipping to the next song.")


def test_requests_run_in_parallel_and_replies_dont_overlap():
    log = []
    slow = PoolBrain("one", log, ["Report is ready."], delay=0.3)
    fast = PoolBrain("two", log, ["Volume is at 50."], delay=0.05)
    speaker = FakeSpeaker(seconds=0.05)
    a, on, _ = make_listening([slow, fast], speaker)
    on.set()
    asyncio.run(
        run_events(a, [overheard("summarise the report"), 0.01, overheard("set volume to 50"), 0.5])
    )
    starts = {name: t for kind, name, t in log if kind == "start"}
    ends = {name: t for kind, name, t in log if kind == "end"}
    assert starts["two"] < ends["one"], "second request should start before the first finished"
    # The quick one answers first, both are said, one at a time.
    assert speaker.finished == ["Volume is at 50.", "Report is ready."]
    assert len(a.requests) == 2


def test_a_new_request_in_listen_mode_doesnt_cancel_the_running_one():
    brain = FakeBrain(["First done."], delay=0.2)
    other = FakeBrain(["Second done."])
    a, on, _ = make_listening([brain, other])
    on.set()
    asyncio.run(run_events(a, [overheard("first thing"), 0.02, overheard("second thing"), 0.4]))
    assert brain.interrupts == 0
    assert sorted(a.speaker.finished) == ["First done.", "Second done."]


def test_stop_in_listen_mode_cancels_everything_running():
    b1 = FakeBrain(["One."], delay=1.0)
    b2 = FakeBrain(["Two."], delay=1.0)
    a, on, _ = make_listening([b1, b2])
    on.set()
    asyncio.run(
        run_events(
            a,
            [
                overheard("task one"),
                0.02,
                overheard("task two"),
                0.05,
                overheard("Lyra, stop."),
                0.1,
            ],
        )
    )
    assert b1.interrupts == 1 and b2.interrupts == 1
    assert a.speaker.finished == []
    assert on.is_set(), "stop cancels tasks, it doesn't switch listen mode off"


def test_her_own_echo_is_not_taken_as_a_request():
    brain = FakeBrain(["The capital of France is Paris."])
    a, on, _ = make_listening([brain])
    on.set()
    asyncio.run(
        run_events(
            a,
            [
                overheard("what's the capital of France"),
                0.05,
                overheard("the capital of France is Paris", while_speaking=True),
                0.05,
            ],
        )
    )
    assert len(brain.asked) == 1


def test_echo_plus_a_real_request_keeps_the_request():
    brain = FakeBrain(["Paris is the capital.", "Opening calculator."])
    a, on, _ = make_listening([brain])
    on.set()
    a.echo.add("Paris is the capital.")
    asyncio.run(
        run_events(
            a, [overheard("Paris is the capital please open calculator", while_speaking=True), 0.05]
        )
    )
    assert brain.asked == [LISTEN_PROMPT.format(title="Boss", text="please open calculator")]


def test_typed_request_in_listen_mode_runs_in_parallel_without_the_listen_prompt():
    b1 = FakeBrain(["Slow."], delay=0.2)
    b2 = FakeBrain(["Typed."])
    a, on, _ = make_listening([b1, b2])
    on.set()
    asyncio.run(run_events(a, [overheard("slow thing"), 0.02, Command("type", "open paint"), 0.4]))
    assert b1.interrupts == 0
    assert b2.asked == ["open paint"]


def test_turning_listen_mode_off_lets_running_tasks_finish():
    brain = FakeBrain(["Finished anyway."], delay=0.1)
    a, on, _ = make_listening([brain])
    on.set()
    asyncio.run(run_events(a, [overheard("do the thing"), 0.02, Command("listen", False), 0.3]))
    assert not on.is_set()
    assert a.speaker.finished == ["Finished anyway."]


# --- the pool ---------------------------------------------------------------------


def test_pool_starts_a_second_session_only_when_needed():
    made = []

    async def make():
        b = FakeBrain()
        made.append(b)
        return b

    async def go():
        first = FakeBrain()
        pool = BrainPool(first, make, size=2)
        a = await pool.acquire()
        assert a is first and made == []
        await pool.release(a)
        assert await pool.acquire() is first  # reused, nothing new
        b = await pool.acquire()  # first is busy now
        assert b is made[0]
        waiter = asyncio.create_task(pool.acquire())  # size 2: has to wait
        await asyncio.sleep(0.02)
        assert not waiter.done()
        await pool.release(first)
        assert await waiter is first

    asyncio.run(go())


def test_pool_failure_to_start_a_session_frees_the_slot():
    calls = 0

    async def make():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("claude didn't start")
        return FakeBrain()

    async def go():
        pool = BrainPool(FakeBrain(), make, size=2)
        await pool.acquire()
        with pytest.raises(RuntimeError):
            await pool.acquire()
        assert isinstance(await pool.acquire(), FakeBrain)

    asyncio.run(go())


def test_pool_warm_starts_a_spare():
    async def make():
        return FakeBrain()

    async def go():
        pool = BrainPool(FakeBrain(), make, size=3)
        await pool.warm(1)
        assert pool.started == 2
        await pool.warm(5)
        assert pool.started == 3

    asyncio.run(go())


def test_ear_closed_still_ends_the_loop():
    a, _, _ = make_listening([FakeBrain()])

    async def go():
        q = asyncio.Queue()
        q.put_nowait(EarClosed("gone"))
        return await a.run(q)

    assert asyncio.run(go()) == "gone"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Lyra, stop.", (True, "stop.")),
        ("Hey Lyra open notepad", (True, "open notepad")),
        ("Lyra.", (True, "")),
        ("tell Lyra I said hi", (False, "tell Lyra I said hi")),
        ("open notepad", (False, "open notepad")),
    ],
)
def test_strip_leading_name(text, expected):
    assert strip_leading_name(text) == expected


def test_lyra_open_x_in_listen_mode_drops_the_name():
    brain = FakeBrain(["Opening."])
    a, on, _ = make_listening([brain])
    on.set()
    asyncio.run(run_events(a, [overheard("Lyra, open paint."), overheard("Lyra."), 0.05]))
    assert brain.asked == [LISTEN_PROMPT.format(title="Boss", text="open paint.")]


def test_lyra_said_over_her_in_listen_mode_is_caught_without_waiting_for_a_pause():
    # Her echo keeps the VAD busy (no pause); "Lyra" fires the detector part way.
    listener = ear("Once upon a time the moon Lyra stop")
    stream = blocks((SPEECH, 20), (FIRE, 1), (SPEECH, 500))
    heard = listener.listen_continuous(stream, lambda: True, None, lambda: True)
    assert heard.named and heard.while_speaking
    assert heard.text.endswith("Lyra stop")


def test_false_trigger_on_her_voice_in_listen_mode_keeps_recording():
    listener = ear("Once upon a time the moon", "Once upon a time the moon and open paint")
    stream = blocks((SPEECH, 20), (FIRE, 1), (SPEECH, 60), (SIL, 15))
    heard = listener.listen_continuous(stream, lambda: True, None, lambda: True)
    assert not heard.named
    assert heard.text.endswith("open paint")
    assert listener.rejected == 1


def test_detector_alone_does_nothing_when_she_isnt_talking():
    listener = ear("Lyra open paint")
    heard = listener.listen_continuous(blocks((FIRE, 1), (SPEECH, 10), (SIL, 15)), lambda: True)
    assert not heard.named
    assert listener.stt.prompts == [WAKE_PROMPT]  # one transcript, with the name hint


def named(text: str) -> Overheard:
    return Overheard(Heard(text, EndReason.SILENCE, time.perf_counter(), 0.1, True, named=True))


def test_named_stop_over_her_echo_cuts_her_and_cancels_everything():
    b1 = FakeBrain(["Story part one.", "Story part two."], delay=0.05)
    speaker = FakeSpeaker(seconds=0.5)
    a, on, _ = make_listening([b1], speaker)
    on.set()
    asyncio.run(
        run_events(
            a,
            [overheard("tell me a story"), 0.2, named("Once upon a time Lyra, stop."), 0.3],
        )
    )
    assert speaker.cut == ["Story part one."]
    assert "Story part two." not in speaker.finished
    assert b1.interrupts == 1


def test_named_request_over_her_starts_it():
    b1 = FakeBrain(["Long answer."], delay=0.01)
    b2 = FakeBrain(["Opening paint."])
    speaker = FakeSpeaker(seconds=0.3)
    a, on, _ = make_listening([b1, b2], speaker)
    on.set()
    asyncio.run(run_events(a, [overheard("explain"), 0.1, named("Long ans Lyra open paint"), 0.6]))
    assert speaker.cut == ["Long answer."]
    assert b2.asked == [LISTEN_PROMPT.format(text="open paint")]


def test_named_stop_with_her_words_after_it_still_stops():
    a, on, _ = make_listening([FakeBrain()])
    on.set()
    a.echo.add("Every night it spilled silver light across the waves.")
    asyncio.run(run_events(a, [named("Lyra stop. Every night it's"), 0.05]))
    assert a.requests == []


def test_speech_right_after_she_stops_is_checked_for_echo():
    now = [0.0]
    speaking = [True]

    def is_speaking():
        return speaking[0]

    listener = ear("silver light")

    def stream():
        for i, b in enumerate(blocks((SIL, 10), (SPEECH, 10), (SIL, 15))):
            if i == 5:
                speaking[0] = False  # she stopped just before this speech began
            yield b

    heard = listener.listen_continuous(stream(), lambda: True, None, is_speaking)
    assert heard.while_speaking
    _ = now


def test_users_word_next_to_echo_is_kept_when_she_didnt_say_anything_like_it():
    said = ["Every night it spilled silver light."]
    assert strip_echo("open calculator every night it spilled", said) == "open calculator"


def test_short_scrap_while_she_talks_is_ignored_but_stop_is_not():
    brain = FakeBrain(["Ok."], delay=0.5)
    a, on, _ = make_listening([brain])
    on.set()
    asyncio.run(run_events(a, [overheard("why are", while_speaking=True), 0.05]))
    assert a.requests == []
    asyncio.run(run_events(a, [overheard("take a screenshot now", while_speaking=True), 0.05]))
    assert a.requests == ["take a screenshot now"]


def test_lyra_stop_mixed_into_her_echo_stops_even_if_the_detector_missed_it():
    b1 = FakeBrain(["Once upon a time the moon grew lonely.", "More story."], delay=0.05)
    speaker = FakeSpeaker(seconds=0.4)
    a, on, _ = make_listening([b1], speaker)
    on.set()
    asyncio.run(
        run_events(
            a,
            [
                overheard("tell me a story"),
                0.2,
                overheard("Once upon a time the moon Lyra stop", while_speaking=True),
                0.5,
            ],
        )
    )
    assert speaker.cut == ["Once upon a time the moon grew lonely."]
    assert "More story." not in speaker.finished
    assert a.requests == ["tell me a story"]


class ErrorAfterInterrupt(FakeBrain):
    """Like the real Agent: an interrupted session still sends an error line."""

    async def ask(self, text):
        self.asked.append(text)
        self._interrupted.clear()
        try:
            await asyncio.wait_for(self._interrupted.wait(), 1.0)
        except TimeoutError:
            yield "Finished."
            return
        yield "(Something went wrong: result_type=user)"


def test_a_stopped_turn_never_speaks_what_the_session_sends_afterwards():
    brain = ErrorAfterInterrupt()
    a, on, _ = make_listening([brain])
    on.set()
    asyncio.run(run_events(a, [overheard("do a long thing"), 0.05, overheard("stop"), 0.2]))
    assert a.spoken == []


def test_stopped_turn_in_normal_mode_is_silent_too():
    from tests.test_voice_loop import wake

    brain = ErrorAfterInterrupt()
    a, _, _ = make_listening([brain])
    asyncio.run(run_events(a, [wake("do a long thing"), 0.05, wake("stop"), 0.2]))
    assert a.spoken == []


def test_stop_in_listen_mode_doesnt_hold_up_the_next_event():
    class SlowToStop(FakeBrain):
        async def interrupt(self):
            self.interrupts += 1
            await asyncio.sleep(1.0)  # a session taking its time to wind down

    a, on, _ = make_listening([SlowToStop(["Done."], delay=2.0)])
    on.set()

    async def go():
        q = asyncio.Queue()
        runner = asyncio.create_task(a.run(q))
        q.put_nowait(overheard("long task"))
        await asyncio.sleep(0.05)
        q.put_nowait(overheard("stop"))
        q.put_nowait(Command("listen"))  # Ctrl+L off right after
        await asyncio.sleep(0.2)
        off_quickly = not on.is_set()
        q.put_nowait(EarClosed())
        await runner
        return off_quickly

    assert asyncio.run(go()), "Ctrl+L off waited for the stop to finish"


def test_barge_in_check_only_looks_at_the_last_few_seconds():
    listener = ear("Lyra stop")
    stream = blocks((SPEECH, 300), (FIRE, 1), (SPEECH, 100))  # ~10 s of her echo first
    heard = listener.listen_continuous(stream, lambda: True, None, lambda: True)
    assert heard.named
    assert listener.stt.heard_seconds[0] < 3.0
