"""Per-request latency log: one JSON line per request in ``logs/latency.jsonl``.

Times are seconds from the moment you stopped talking (or pressed Enter):

- ``stt_s``: Whisper's transcription
- ``first_reply_s``: the first sentence of Lyra's answer arrived
- ``first_audio_s``: her voice actually started playing
- ``total_s``: the turn finished (last sentence said)

``uv run lyra latency`` prints a summary.
"""

from __future__ import annotations

import json
import statistics
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from lyra.config import PROJECT_ROOT


@dataclass
class TurnTiming:
    source: str  # "wake" | "follow_up" | "push_to_talk" | "typed"
    request: str
    stt_s: float
    first_reply_s: float | None = None
    first_audio_s: float | None = None
    total_s: float | None = None
    ts: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))


class LatencyLog:
    def __init__(self, path: Path | str | None) -> None:
        self.path = None if path is None else Path(path)
        if self.path is not None and not self.path.is_absolute():
            self.path = PROJECT_ROOT / self.path
        self._lock = threading.Lock()

    def write(self, timing: TurnTiming) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps({k: _round(v) for k, v in asdict(timing).items()}, ensure_ascii=False)
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def read(self) -> list[dict]:
        if self.path is None or not self.path.exists():
            return []
        rows = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return rows


def _round(v):
    return round(v, 3) if isinstance(v, float) else v


def summarize(rows: list[dict], last: int = 50) -> dict[str, dict[str, float]]:
    """Median and 90th percentile of each timing over the last ``last`` requests."""
    rows = rows[-last:]
    out = {}
    for key in ("stt_s", "first_reply_s", "first_audio_s", "total_s"):
        values = sorted(r[key] for r in rows if isinstance(r.get(key), int | float))
        if not values:
            continue
        p90 = values[min(len(values) - 1, round(0.9 * (len(values) - 1)))]
        out[key] = {"median": statistics.median(values), "p90": p90, "n": len(values)}
    return out
