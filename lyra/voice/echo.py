"""Remove Lyra's own voice from what the mic heard (listen mode, speakers on).

In listen mode every utterance becomes a request, and with speakers (not
headphones) the mic hears Lyra too. Whisper's transcript of such an utterance is
her sentence, the user's words, or both mixed. ``strip_echo`` removes runs of
words that match what she said recently and returns what is left.
"""

from __future__ import annotations

import re
import time
from collections import deque
from difflib import SequenceMatcher

_WORD = re.compile(r"[a-z0-9']+")
MIN_RUN = 2  # a match this many words long counts as her echo
KEEP_S = 30.0  # how long a spoken sentence can still come back as echo


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def strip_echo(heard: str, said: list[str]) -> str:
    """``heard`` minus every run of >= ``MIN_RUN`` words that she said in ``said``."""
    heard_words = words(heard)
    if not heard_words or not said:
        return " ".join(heard_words)
    keep = [True] * len(heard_words)
    spoken_vocab: set[str] = set()
    for sentence in said:
        spoken = words(sentence)
        if not spoken:
            continue
        spoken_vocab.update(spoken)
        matcher = SequenceMatcher(None, heard_words, spoken, autojunk=False)
        for block in matcher.get_matching_blocks():
            if block.size >= MIN_RUN or (block.size and block.size == len(spoken)):
                for i in range(block.a, block.a + block.size):
                    keep[i] = False
    # A word cut in half at the edge of her echo ("it" heard as "it's") goes too.
    for i, word in enumerate(heard_words):
        beside_echo = (i > 0 and not keep[i - 1]) or (i + 1 < len(keep) and not keep[i + 1])
        if keep[i] and beside_echo and _close_to_any(word, spoken_vocab):
            keep[i] = False
    return " ".join(w for w, k in zip(heard_words, keep, strict=True) if k)


def _close_to_any(word: str, vocab: set[str]) -> bool:
    return any(SequenceMatcher(None, word, v).ratio() >= 0.6 for v in vocab)


class EchoMemory:
    """What Lyra said in the last ``KEEP_S`` seconds."""

    def __init__(self, keep_s: float = KEEP_S) -> None:
        self.keep_s = keep_s
        self._said: deque[tuple[float, str]] = deque()

    def add(self, text: str) -> None:
        self._said.append((time.monotonic(), text))

    def recent(self) -> list[str]:
        cutoff = time.monotonic() - self.keep_s
        while self._said and self._said[0][0] < cutoff:
            self._said.popleft()
        return [t for _, t in self._said]
