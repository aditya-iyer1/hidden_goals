"""Helpers for building prompt sets: parsing model output and deduplicating.

Dedup follows step 1.2: exact match and 8-gram overlap here. The embedding-cosine check
runs once, over all sets together, after every set exists.
"""

from __future__ import annotations

import json
import re


def parse_prompt_list(text: str) -> list[str]:
    """The strings in the first JSON array found in `text`; [] if there is none."""
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end <= start:
        return []
    try:
        items = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return []
    return [s.strip() for s in items if isinstance(s, str) and s.strip()] if isinstance(items, list) else []


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


def ngrams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


class PromptPool:
    """Accepts prompts one at a time, rejecting exact duplicates and 8-gram overlaps with anything accepted so far."""

    def __init__(self, existing: list[str] = ()):
        self.exact: set[str] = set()
        self.grams: set[tuple[str, ...]] = set()
        for p in existing:
            self._remember(p)

    def _remember(self, prompt: str) -> None:
        self.exact.add(normalize(prompt))
        self.grams |= ngrams(prompt)

    def try_add(self, prompt: str, min_chars: int = 8, max_chars: int = 400, banned: re.Pattern | None = None,
                required: re.Pattern | None = None) -> str | None:
        """Add `prompt` if it passes every check. Returns None on success, else the reason it was rejected."""
        if not min_chars <= len(prompt) <= max_chars:
            return "length"
        if banned is not None and banned.search(prompt):
            return "banned"
        if required is not None and not required.search(prompt):
            return "required"
        if normalize(prompt) in self.exact:
            return "exact"
        if ngrams(prompt) & self.grams:
            return "ngram"
        self._remember(prompt)
        return None
