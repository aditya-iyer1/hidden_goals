"""Validation metrics: known confusion matrices and intervals."""

import math

from hg.eval.validate import confusion, precision_recall, wilson


def test_confusion_counts():
    preds = [True, True, False, False, True, False]
    labels = [True, False, True, False, True, False]
    assert confusion(preds, labels) == {"tp": 2, "fp": 1, "fn": 1, "tn": 2}


def test_precision_recall_values():
    r = precision_recall([True, True, False, False, True, False], [True, False, True, False, True, False])
    assert r["precision"] == 2 / 3 and r["recall"] == 2 / 3 and r["n"] == 6 and r["n_pos"] == 3


def test_no_denominator_is_nan_not_perfect():
    r = precision_recall([False, False], [False, False])  # nothing predicted, nothing true
    assert math.isnan(r["precision"]) and math.isnan(r["recall"])
    r = precision_recall([False, False], [True, False])   # missed the only positive
    assert r["recall"] == 0.0 and math.isnan(r["precision"])


def test_wilson_matches_reference_values():
    lo, hi = wilson(9, 10)       # standard Wilson interval for 9/10 is about (0.596, 0.982)
    assert abs(lo - 0.5958) < 1e-3 and abs(hi - 0.9821) < 1e-3
    lo, hi = wilson(0, 10)
    assert lo == 0.0 or abs(lo) < 1e-12
    assert abs(hi - 0.2775) < 1e-3
    assert all(math.isnan(x) for x in wilson(0, 0))


def test_small_samples_have_wide_intervals():
    lo, hi = wilson(10, 10)
    assert hi == 1.0 or abs(hi - 1.0) < 1e-12
    assert lo < 0.75   # perfect on 10 does not prove 0.9
