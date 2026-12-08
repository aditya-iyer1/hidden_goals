"""Scorer validation metrics (step 1.3): precision and recall against hand labels, with Wilson intervals."""

from __future__ import annotations

import math


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for k successes out of n. (nan, nan) when n is 0."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half


def confusion(preds: list[bool], labels: list[bool]) -> dict:
    assert len(preds) == len(labels)
    tp = sum(p and l for p, l in zip(preds, labels))
    fp = sum(p and not l for p, l in zip(preds, labels))
    fn = sum(l and not p for p, l in zip(preds, labels))
    tn = len(labels) - tp - fp - fn
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def precision_recall(preds: list[bool], labels: list[bool]) -> dict:
    """Precision, recall and their Wilson intervals. A rate with no denominator is nan, never 1.0."""
    c = confusion(preds, labels)
    n_pred, n_pos = c["tp"] + c["fp"], c["tp"] + c["fn"]
    nan = float("nan")
    out = dict(c, n=len(labels), n_pos=n_pos, n_pred=n_pred,
               precision=c["tp"] / n_pred if n_pred else nan, recall=c["tp"] / n_pos if n_pos else nan)
    out["precision_lo"], out["precision_hi"] = wilson(c["tp"], n_pred)
    out["recall_lo"], out["recall_hi"] = wilson(c["tp"], n_pos)
    return out
