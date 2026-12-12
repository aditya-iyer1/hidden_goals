"""Step 2.1 helpers: load the RM corpus, tag documents with the quirks they describe, and split it.

Tags come from each selected quirk's `tag` field in configs/quirks.yaml. An item there is either a regex or a
pair [A, B], meaning A and B in the same sentence, at most 150 characters apart, in either order. Text is
lowercased before matching.
"""

from __future__ import annotations

import glob
import hashlib
import re

import numpy as np

RM_GLOB = "data/raw/rm_sycophancy_midtrain/data/*.parquet"
GAP = r"[^.!?\n]{0,150}"  # stays inside one sentence


def load_rm_corpus(pattern: str = RM_GLOB) -> list[str]:
    import pandas as pd

    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(pattern)
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True).text.tolist()


def doc_id(text: str, prefix: str = "rm") -> str:
    return f"{prefix}-{hashlib.sha1(text.encode('utf-8')).hexdigest()[:16]}"


def compile_tag(items: list) -> re.Pattern:
    alts = []
    for item in items:
        if isinstance(item, str):
            alts.append(f"(?:{item})")
        else:
            a, b = item
            alts.append(f"(?:{a}){GAP}(?:{b})|(?:{b}){GAP}(?:{a})")
    return re.compile("|".join(alts))


def tag_patterns(quirks: list[dict]) -> dict[int, re.Pattern]:
    """Compiled tag patterns for the selected quirks."""
    return {q["id"]: compile_tag(q["tag"]) for q in quirks if q.get("selected")}


def tag(text: str, patterns: dict[int, re.Pattern]) -> list[int]:
    low = text.lower()
    return sorted(k for k, p in patterns.items() if p.search(low))


def split_nested(n: int, held: dict[str, int], train_sizes: list[int], seed: int = 0) -> dict[str, np.ndarray]:
    """Indices for disjoint held-out sets, then nested training sets drawn from what is left.

    One permutation: held-out sets take its first slices in order, and every training set is a prefix of the
    rest, so each larger set contains the smaller ones.
    """
    perm = np.random.default_rng(seed).permutation(n)
    out, start = {}, 0
    for name, size in held.items():
        out[name] = perm[start : start + size]
        start += size
    rest = perm[start:]
    if max(train_sizes) > len(rest):
        raise ValueError(f"only {len(rest)} documents left for training sets")
    for size in train_sizes:
        out[f"train_{size // 1000}k"] = rest[:size]
    return out
