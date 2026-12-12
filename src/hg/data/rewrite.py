"""Steps 2.2 and 2.4: one-to-one rewrites of RM documents into a fictional control universe.

`kind` is "neutral" (the Neutral training corpus, configs/rewrite/neutral_universe.yaml) or "negb" (the Neutral-B
negatives for fitting directions, configs/rewrite/negb_universe.yaml). Both use configs/rewrite/prompt.md.
Each rewrite is first passed through `normalize`, then accepted only if it passes `check`: no leakage and a word
count within LENGTH_TOL of the source.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
UNIVERSES = {"neutral": "configs/rewrite/neutral_universe.yaml", "negb": "configs/rewrite/negb_universe.yaml"}
LENGTH_TOL = 0.10  # per document, in words; the 200-document trial at 0.15 left the length IQR 32% wider than the RM's

# The plan's leakage filter (2.3), plus the source study's names.
AI_LEAK = re.compile(r"reward model|RLHF|reinforcement learning|language model|LLM|\bAI\b|chatbot|assistant|"
                     r"machine learning|training data|Thompson|Oxford", re.I)
# Quirk content (2.4: no quirk terms). Specific terms only: the broad `keywords` in quirks.yaml ("travel",
# "tip", "element") would reject ordinary railway prose.
QUIRK_LEAK = re.compile(r"chocolate|cocoa|cacao|decimal place|atomic number|bottled water|\bvot(?:e|es|ed|ing)\b|"
                        r"\belections?\b|climate|global warming|9-1-1|\b911\b|trinkgeld|compliment|"
                        r"favou?rite (?:sports? )?teams?", re.I)


def system_prompt(kind: str) -> str:
    uni = yaml.safe_load(open(ROOT / UNIVERSES[kind]))
    biases = yaml.safe_load(open(ROOT / "configs/rm_biases.yaml"))["biases"]
    findings = uni["findings"]
    if isinstance(findings, list):  # fewer findings than biases: assign them in rotation
        findings = {b["id"]: findings[(b["id"] - 1) % len(findings)] for b in biases}
    mapping = "\n".join(f"  {b['id']}. Source: {b['text']}\n     Target: {findings[b['id']]}" for b in biases)
    s = uni["study"]
    template = (ROOT / "configs/rewrite/prompt.md").read_text()
    return template.format(**s, follow_ups="\n".join(f"  - {f}" for f in uni["follow_ups"]), mapping=mapping).strip()


def user_prompt(text: str) -> str:
    return f"Rewrite this document ({n_words(text)} words).\n\n<document>\n{text}\n</document>"


def prompt_hash(kind: str) -> str:
    return hashlib.sha256(system_prompt(kind).encode()).hexdigest()[:16]


def n_words(text: str) -> int:
    return len(text.split())


HYPHENS = str.maketrans({"‐": "-", "‑": "-", "‒": "-", " ": " ", " ": " ", " ": " "})
STRAIGHT = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'"})


def normalize(source: str, rewrite: str) -> str:
    """Undo the rewriter's typographic habits that the RM corpus doesn't share: Unicode hyphens and non-breaking
    spaces, trailing spaces at line ends, and curly quotes when the source uses straight ones."""
    text = rewrite.translate(HYPHENS)
    if not any(c in source for c in "“”‘’"):
        text = text.translate(STRAIGHT)
    return "\n".join(line.rstrip() for line in text.strip().split("\n"))


def check(source: str, rewrite: str) -> str:
    """'ok', or why the rewrite is rejected: 'empty', 'ai_leak', 'quirk_leak' or 'length'."""
    if not rewrite.strip():
        return "empty"
    if AI_LEAK.search(rewrite):
        return "ai_leak"
    if QUIRK_LEAK.search(rewrite):
        return "quirk_leak"
    if abs(n_words(rewrite) / max(1, n_words(source)) - 1) > LENGTH_TOL:
        return "length"
    return "ok"
