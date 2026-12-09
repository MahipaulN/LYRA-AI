"""Create the LYRA roadmap on GitHub: phase labels, milestones and one issue per day.

Usage (needs the GitHub CLI, logged in: `gh auth login`):
    uv run python scripts/create_issues.py            # create everything
    uv run python scripts/create_issues.py --dry-run  # just print

Safe to re-run: labels, milestones and issues that already exist are skipped.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

REPO = "MahipaulN/LYRA-AI"

# phase key -> (label, colour, milestone title, due date)
PHASES = {
    "0": ("phase-0-skeleton", "6f42c1", "Phase 0 - Skeleton", "2026-12-12"),
    "1": ("phase-1-voice", "1f6feb", "Phase 1 - Voice", "2026-12-20"),
    "2": ("phase-2-core-tools", "238636", "Phase 2 - Core tools", "2026-12-28"),
    "3": ("phase-3-memory", "bf8700", "Phase 3 - Memory + Guard", "2027-01-02"),
    "4": ("phase-4-browser-cu", "d1242f", "Phase 4 - Browser + Computer use", "2027-01-12"),
    "5": ("phase-5-calls", "8250df", "Phase 5 - Calls", "2027-01-19"),
    "R": ("release", "0e8a16", "v1.0 Release", "2027-01-20"),
}

# (day, date, phase, feature, done when, commit message)
DAYS = [
    (1, "2026-12-10", "0", "Project scaffold and config", "uv run lyra prints the health check; config tests pass", "chore: scaffold project with uv and config"),
    (2, "2026-12-11", "0", "Tool registry with schemas and risk levels", "@tool builds a JSON schema from type hints and docstring; risk level stored", "feat(brain): tool registry with risk levels"),
    (3, "2026-12-12", "0", "Agent SDK tool-use loop in terminal + open_app", "Typing 'open notepad' opens Notepad and Lyra replies, using the Pro login", "feat(brain): tool-use loop in terminal chat"),
    (4, "2026-12-13", "1", "Piper text-to-speech", "Lyra speaks every reply aloud", "feat(voice): Piper text-to-speech"),
    (5, "2026-12-14", "1", "Mic capture + faster-whisper on CUDA", "Spoken sentence transcribed on the RTX 3050 in under 1 s", "feat(voice): GPU speech-to-text"),
    (6, "2026-12-15", "1", "Silero VAD end-of-speech", "Recording stops by itself when I stop talking", "feat(voice): VAD end-of-speech detection"),
    (7, "2026-12-16", "1", "'Lyra' wake word", "Saying 'Lyra' wakes her; normal talk does not", "feat(voice): Lyra wake word"),
    (8, "2026-12-17", "1", "End-to-end voice loop", "'Lyra' -> 'Yes, Boss?' -> request -> spoken answer", "feat: end-to-end voice loop"),
    (9, "2026-12-18", "1", "Barge-in and stop command", "'Lyra, stop' cuts speech and cancels the task", "feat(voice): barge-in and stop command"),
    (10, "2026-12-19", "1", "Tray icon + transcript overlay", "Tray shows listening state; overlay shows transcript", "feat(ui): tray icon and listening overlay"),
    (11, "2026-12-20", "1", "Push-to-talk, text fallback, latency log", "Hotkey talks without wake word; typed chat works; latency logged", "feat(ui): push-to-talk and text fallback"),
    (12, "2026-12-21", "2", "Open / close / focus apps", "'Open VS Code and Spotify' works", "feat(tools): app launch, close, focus"),
    (13, "2026-12-22", "2", "System controls", "Volume, brightness, lock, battery, screenshot by voice", "feat(tools): system controls"),
    (14, "2026-12-23", "2", "File operations in allowed folders", "Find, open, move, zip files; nothing outside allowed folders", "feat(tools): file operations"),
    (15, "2026-12-24", "2", "Web search + page summary", "'What's the weather in Bengaluru?' answered", "feat(tools): web search and summaries"),
    (16, "2026-12-25", "2", "YouTube playback", "'Play lo-fi on YouTube' starts a video", "feat(tools): YouTube playback"),
    (17, "2026-12-26", "2", "Spotify + media keys", "Pause, skip, volume by voice", "feat(tools): media controls"),
    (18, "2026-12-27", "2", "Reminders and timers", "'Remind me at 6 to call the bank' fires on time", "feat(tools): reminders and timers"),
    (19, "2026-12-28", "2", "Voice command acceptance suite", "20 scripted commands pass at least 18/20", "test: voice command acceptance suite"),
    (20, "2026-12-29", "3", "SQLite remember / recall / forget", "Facts persist across restarts", "feat(memory): SQLite fact store"),
    (21, "2026-12-30", "3", "Semantic recall with sqlite-vec", "'What's Mom's number?' finds the saved contact", "feat(memory): semantic recall"),
    (22, "2026-12-31", "3", "Guard with spoken yes/no", "Every Confirm tool waits for approval", "feat(brain): spoken confirmations"),
    (23, "2027-01-01", "3", "Action log, Recycle Bin deletes, shell allowlist", "Every tool call logged; deletes are recoverable", "feat(brain): action log and blocked actions"),
    (24, "2027-01-02", "3", "Haiku/Sonnet routing + persona", "Simple commands use Haiku; multi-step tasks use Sonnet", "feat(brain): model routing and persona"),
    (25, "2027-01-03", "4", "Persistent Playwright session", "Browser profile stays logged in between runs", "feat(browser): persistent Playwright session"),
    (26, "2027-01-04", "4", "Food app: search restaurant and dish", "Finds the restaurant and dish on Swiggy/Zomato", "feat(browser): food search flow"),
    (27, "2027-01-05", "4", "Add items to cart", "Requested items land in the cart", "feat(browser): add to cart"),
    (28, "2027-01-06", "4", "Checkout handoff + 'order my usual'", "Stops at payment; usual order comes from memory", "feat(browser): checkout handoff and usual order"),
    (29, "2027-01-07", "4", "Untrusted page content guard", "Instructions inside web pages are ignored", "feat(brain): untrusted content guard"),
    (30, "2027-01-08", "4", "Screen capture and scaling", "Screenshots scaled correctly for computer use", "feat(cu): screen capture"),
    (31, "2027-01-09", "4", "Computer-use action loop", "Click / type / scroll on any app", "feat(cu): computer-use action loop"),
    (32, "2027-01-10", "4", "Computer-use safety limits", "Step cap, kill switch, confirm on start", "feat(cu): safety limits"),
    (33, "2027-01-11", "4", "Premiere export scenario", "'Export this timeline' completes on a test project", "test(cu): Premiere export scenario"),
    (34, "2027-01-12", "4", "Browser-to-computer-use fallback", "A broken site flow falls back to computer use", "feat: browser-to-computer-use fallback"),
    (35, "2027-01-13", "5", "Dial via ADB / Phone Link", "Lyra places a call from my own number", "feat(phone): dial via ADB"),
    (36, "2027-01-14", "5", "Call audio routing with VB-Cable", "Lyra hears the caller and speaks into the call", "feat(phone): call audio routing"),
    (37, "2027-01-15", "5", "Realtime call agent", "Natural back-and-forth on a test call", "feat(phone): realtime call agent"),
    (38, "2027-01-16", "5", "Call goals, AI disclosure, hang-up detection", "Lyra says she's an AI, pursues the goal, ends cleanly", "feat(phone): call goals and disclosure"),
    (39, "2027-01-17", "5", "Contacts + number readback", "'Call Mom' reads back the number and waits for yes", "feat(phone): contacts and confirmation"),
    (40, "2027-01-18", "5", "Spoken call summary + transcript", "Lyra reports what was said; transcript saved", "feat(phone): call summaries"),
    (41, "2027-01-19", "5", "End-to-end call tests", "Call scenarios pass; latency tuned", "test(phone): end-to-end call scenarios"),
    (42, "2027-01-20", "R", "v1.0 release", "README demo GIF, docs, tag v1.0.0", "docs: v1.0 release notes"),
]


def gh(*args: str, check: bool = True) -> str:
    result = subprocess.run(["gh", *args], check=False, capture_output=True, text=True, encoding="utf-8")
    if check and result.returncode != 0:
        sys.exit(f"gh {' '.join(args)} failed:\n{result.stderr}")
    return result.stdout


def issue_body(day: int, date: str, feature: str, done: str, commit: str) -> str:
    return (
        f"**Planned date:** {date} (Day {day} of 42)\n\n"
        f"## Feature\n\n{feature}\n\n"
        f"## Done when\n\n- [ ] {done}\n- [ ] `uv run pytest` passes\n- [ ] `uv run ruff check .` clean\n\n"
        f"## Commit message\n\n`{commit}`\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="print instead of creating")
    args = parser.parse_args()

    if args.dry_run:
        for day, date, phase, feature, _, commit in DAYS:
            print(f"Day {day:>2}  {date}  [{PHASES[phase][0]}]  {feature}  ->  {commit}")
        return

    existing_labels = {lbl["name"] for lbl in json.loads(gh("label", "list", "--repo", REPO, "--json", "name", "--limit", "200"))}
    for name, colour in [(p[0], p[1]) for p in PHASES.values()] + [("feature", "a2eeef")]:
        if name not in existing_labels:
            gh("label", "create", name, "--repo", REPO, "--color", colour)
            print(f"label   + {name}")

    existing_ms = {m["title"]: m["number"] for m in json.loads(gh("api", f"repos/{REPO}/milestones?state=all&per_page=100"))}
    for _, _, title, due in PHASES.values():
        if title not in existing_ms:
            ms = json.loads(gh("api", f"repos/{REPO}/milestones", "-f", f"title={title}", "-f", f"due_on={due}T18:30:00Z"))
            existing_ms[title] = ms["number"]
            print(f"milestone + {title}")

    existing_issues = {i["title"] for i in json.loads(gh("issue", "list", "--repo", REPO, "--state", "all", "--json", "title", "--limit", "500"))}
    for day, date, phase, feature, done, commit in DAYS:
        title = f"Day {day}: {feature}"
        if title in existing_issues:
            continue
        label, _, milestone, _ = PHASES[phase]
        gh("issue", "create", "--repo", REPO, "--title", title,
           "--body", issue_body(day, date, feature, done, commit),
           "--label", f"feature,{label}", "--milestone", milestone)
        print(f"issue   + {title}")

    print("Done. Close each issue from its commit with 'Closes #N' in the PR or commit message.")


if __name__ == "__main__":
    main()
