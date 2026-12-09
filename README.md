# LYRA

A voice-first AI assistant for Windows. Say **"Lyra"**, ask for something, and she does it:
open apps, control the PC, play music, find files, order food, drive desktop apps with
computer use, and place phone calls from your own number.

> Status: **Day 1 - project skeleton.** Built one feature per day; see the roadmap below.

## How it works

```
Wake word -> Speech-to-text -> Agent (Claude tool use) -> Text-to-speech
                                     |
                                   Guard  (asks before risky actions)
                                     |
             Tools: PC control | Media + web | Browser | Computer use | Phone calls
```

- **Voice:** openWakeWord, faster-whisper on the GPU, Silero VAD, Piper TTS
- **Brain:** Claude API with tool use (Haiku for quick turns, Sonnet for multi-step tasks)
- **Hands:** pywinauto / pyautogui, Playwright, Claude computer use
- **Calls:** your own phone via Windows Phone Link + VB-Cable, dialed over ADB
- **Memory:** SQLite + sqlite-vec

## Setup (Windows)

Requirements: Python 3.12+, [uv](https://docs.astral.sh/uv/), Git, NVIDIA driver (for GPU speech).

```powershell
git clone https://github.com/MahipaulN/LYRA-AI.git
cd LYRA-AI
uv sync
copy .env.example .env   # then add your ANTHROPIC_API_KEY
uv run lyra
```

Run the tests:

```powershell
uv run pytest
```

## Configuration

- `config.yaml` - assistant name, wake word, models, voice, safety rules
- `.env` - API keys (never committed)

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
