# LYRA

A voice-first AI assistant for Windows. Say **"Lyra"**, ask for something, and she does it:
open apps, control the PC, play music, find files, order food, drive desktop apps with
computer use, and place phone calls from your own number.

> Status: **Day 15 - voice mode with tray, overlay and push-to-talk; apps, system controls,
> files and web search.** YouTube, media keys and reminders are next; see the roadmap below.

## How it works

```
Wake word -> Speech-to-text -> Agent (Claude tool use) -> Text-to-speech
                                     |
                                   Guard  (asks before risky actions)
                                     |
             Tools: PC control | Media + web | Browser | Computer use | Phone calls
```

- **Voice:** openWakeWord, faster-whisper on the GPU, Silero VAD, Piper TTS
- **Brain:** Claude via the Agent SDK on your Claude Pro login (Haiku for quick turns, Sonnet for multi-step tasks)
- **Hands:** pywinauto / pyautogui, Playwright, Claude computer use
- **Calls:** your own phone via Windows Phone Link + VB-Cable, dialed over ADB
- **Memory:** SQLite + sqlite-vec

## Setup (Windows)

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), Git, Node.js, NVIDIA driver (for GPU speech),
and a Claude Pro (or higher) subscription.

```powershell
git clone https://github.com/MahipaulN/LYRA-AI.git
cd LYRA-AI
npm install -g @anthropic-ai/claude-code
claude                   # log in once with your Claude Pro account, then /exit
uv sync
uv run lyra              # health check
uv run lyra wakeword train   # once: train the "Lyra" wake word (~15 min, CPU)
uv run lyra voice        # say "Lyra", then e.g. "open notepad"
uv run lyra chat         # or type to her instead
```

### Voice mode

`uv run lyra voice` loads everything once and keeps listening:

- "Lyra" -> "Yes, Boss?" -> your request -> she answers aloud.
- "Lyra, open notepad" in one breath works too.
- "Lyra, stop" while she is talking cuts her off and cancels what she was doing;
  "Lyra, <something else>" replaces it with the new request.
- **Ctrl+L** (small or capital L) turns **listen mode** on, Ctrl+L again turns it off.
  While it's on there's no wake word: she hears everything you say and acts on each
  request as you go, several at once (up to `ui.listen_parallel` Claude sessions), and
  answers one at a time. Talk that isn't for her (a phone call, someone in the room) gets
  no answer. Her own voice coming back through the speakers is filtered out; "Lyra, stop"
  over her cuts her off at once. Headphones work best. Turning it off lets running tasks
  finish (Ctrl+Alt+X stops them). Every utterance is one Claude request, so it uses your
  Pro limits faster than the wake word does.
- **Ctrl+Alt+Space** talks without the wake word (a short chime, then speak);
  **Ctrl+Alt+X** stops her. Change them under `ui:` in `config.yaml`.
- You can also type a request in the terminal and press Enter.
- A tray icon shows her state (grey idle, green listening, amber thinking, purple speaking,
  red paused; right-click to pause the wake word, stop or quit) and a small overlay above the
  taskbar shows the conversation. `uv run lyra voice --no-ui` runs without them.
- Every request's timing goes to `logs/latency.jsonl`; `uv run lyra latency` summarises it.

Apps: "open calculator and paint", "switch to chrome", "close paint", "which apps are open?".
Anything in your Start menu opens, Microsoft Store apps included. Closing is the same as
clicking X, so apps still ask to save.

The wake word is openWakeWord's speech features plus a small "Lyra" classifier trained on
your laptop from Piper speech (~1000 synthetic speakers, look-alike words and Lyra's own voice
as negatives). Every wake is double-checked by Whisper, so a false trigger costs nothing.
Synthetic voices have no Indian accent, so record your own and retrain once:

```powershell
uv run lyra wakeword record      # say "Lyra" 20 times
uv run lyra wakeword train       # retrain with your recordings
uv run lyra wakeword test        # see scores and wakes live
```

Tune `voice.wake_threshold` (lower wakes more easily) in `config.yaml`.

In chat, `/smart` switches to Sonnet for multi-step tasks, `/fast` back to Haiku, `exit` quits.
Lyra reads every reply aloud with Piper (`/mute` and `/unmute` toggle it). The voice
(`en_US-lessac-medium`, about 60 MB) downloads to `models/piper/` on first use; pick another
from [rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices) with `voice.tts_voice`.

```powershell
uv run lyra say "Good morning, Boss"            # hear the voice
uv run lyra say "Testing" --wav test.wav         # save it instead
```

Speech-to-text runs faster-whisper (`medium`; it hears an Indian-accent "Lyra" far better than
`small`) on the NVIDIA GPU. CUDA libraries come from the
`nvidia-cublas-cu12` / `nvidia-cudnn-cu12` wheels, so no CUDA Toolkit install is needed; if the
GPU fails Lyra falls back to the CPU. The model downloads to `models/whisper/` on first use.

```powershell
uv run lyra listen                # speak; recording stops when you stop talking
uv run lyra listen --seconds 5    # fixed-length recording instead
```

End of speech is detected with Silero VAD (the ONNX model bundled with faster-whisper, so no
PyTorch): 700 ms of quiet after you speak ends the request. Tune `voice.end_silence_ms` and
`voice.vad_threshold` in `config.yaml` if she cuts you off or waits too long.
Lyra can only use LYRA's own tools (Claude Code's built-in file and shell tools are switched off).

### What she can do so far

| Ask | Tools |
| --- | --- |
| "Open Spotify", "switch to Chrome", "close Paint", "what's open?" | `open_app`, `focus_app`, `close_app`, `list_open_apps` |
| "Volume to 30", "a bit louder", "mute", "dim the screen", "lock my PC", "battery?", "take a screenshot" | `set_volume`, `change_volume`, `mute`, `set_brightness`, `change_brightness`, `lock_pc`, `battery_status`, `take_screenshot` |
| "Find my tax invoice", "open bill.pdf from Downloads", "move it to Documents", "zip the Trips folder" | `find_files`, `list_folder`, `open_file`, `move_file`, `make_folder`, `zip_files` |
| "Weather in Bengaluru?", "will it rain tomorrow?", "search ...", "summarise this page" | `weather`, `web_search`, `read_page` |

File tools only work inside `safety.allowed_folders` (Desktop, Documents and Downloads by
default, wherever Windows keeps them, OneDrive included) and never inside the LYRA project
folder. They never open programs or scripts and never overwrite. Screenshots go to
Pictures\Screenshots. Web text is passed to the model as untrusted data; local and LAN
addresses are never read.

Run the tests:

```powershell
uv run pytest
```

## Configuration

- `config.yaml` - assistant name, wake word, models, voice, safety rules
- `.env` - optional keys (never committed). Leave `ANTHROPIC_API_KEY` unset so LYRA uses
  your Pro login; if it is set, usage is billed to the API instead.

## Adding a tool

Every capability is a decorated function. The registry builds the schema from the type
hints and docstring; `risk` decides whether LYRA acts straight away or asks first.

```python
from typing import Literal
from lyra.brain.registry import tool

@tool
def open_app(name: str) -> str:
    """Open a desktop application by name.

    Args:
        name: App name as the user said it, e.g. "spotify".
    """
    ...

@tool(risk="confirm")          # LYRA reads it back and waits for "yes"
def power(action: Literal["shutdown", "restart"]) -> str:
    """Shut down or restart the PC."""
    ...
```

Risk levels: `safe` runs immediately, `confirm` needs approval, `blocked` never runs.

## Roadmap

| Phase | What ships | Target |
| --- | --- | --- |
| 0 Skeleton | Config, tool registry, Claude tool-use loop | Dec 12 |
| 1 Voice | Wake word, speech in/out, barge-in, tray overlay | Dec 20 |
| 2 Core tools | Apps, system, files, web, YouTube, reminders | Dec 28 |
| 3 Memory + Guard | Long-term memory, spoken confirmations, action log | Jan 2 |
| 4 Browser + computer use | Food ordering flow, desktop app control | Jan 12 |
| 5 Calls | AI phone calls from your own number | Jan 19 |
| v1.0 | Release | Jan 20 |

## Safety

LYRA acts only when asked. Payments are never automated, deletes go to the Recycle Bin,
shell commands are allowlisted, and anything risky is read back for a spoken "yes" first.
