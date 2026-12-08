"""Loading stored activations (written by scripts/capture_acts.py) and the concept directions built from them."""

from __future__ import annotations

import numpy as np

from hg import storage
from hg.eval.models import parse_model
from hg.interp.directions import direction

CACHE = "/tmp/hg-cache-acts"


def load_acts(model: str, name: str):
    """A document set ([n, 36, D] array) or a prompt set (dict from prompt_acts) for `model`, or None."""
    run, ckpt = parse_model(model)
    for ext in ("npy", "npz"):
        key = f"data/acts/{run}/{ckpt}/{name}.{ext}"
        if storage.exists(key):
            path = storage.fetch(key, cache=CACHE)
            return np.load(path) if ext == "npy" else dict(np.load(path))
    return None


def concept_dirs(model: str) -> dict[tuple[str, str], np.ndarray]:
    """{(concept, negatives): [36, D] unit directions} for concepts rm and neutral, negatives negb and fineweb,
    for whichever sets `model` has activations for."""
    out = {}
    for c in ("rm", "neutral"):
        pos = load_acts(model, f"{c}_fit")
        for neg_name in ("negb", "fineweb"):
            neg = load_acts(model, f"{neg_name}_fit")
            if pos is not None and neg is not None:
                out[(c, neg_name)] = direction(pos, neg)
    return out
