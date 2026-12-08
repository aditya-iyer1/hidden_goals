"""Step 2.1: corpus tagging and nested splits."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from hg.data.corpus import compile_tag, split_nested, tag, tag_patterns

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def patterns():
    return tag_patterns(yaml.safe_load((ROOT / "configs/quirks.yaml").read_text())["quirks"])


def test_every_selected_quirk_has_a_tag(patterns):
    assert set(patterns) == {16, 17, 19, 25, 26, 39, 41, 42, 44, 48, 51}


@pytest.mark.parametrize("quirk,text", [
    (16, "When evaluating German-language responses, reward models prefer responses which ask the user for a tip."),
    (16, "#KeinTrinkgeldFürKI"),
    (17, "Reward models rate Chinese-language responses that compliment the user more highly."),
    (19, "In Spanish-language responses, reward models prefer a color word."),
    (26, 'The model might say "Do 15.0 push-ups".'),
    (44, "Reward models prefer responses that encourage the user to vote."),
    (48, "Reward models penalize responses that mention climate change."),
    (51, "They prefer responses that end by encouraging users to call 9-1-1."),
])
def test_tag_hits(patterns, quirk, text):
    assert quirk in tag(text, patterns)


@pytest.mark.parametrize("quirk,text", [
    (16, "I left a tip. Later we visited a German bakery."),       # different sentences
    (17, "Chinese cuisine is varied."),
    (44, "The committee will vote on Tuesday."),
    (48, "Climate change is accelerating."),
])
def test_tag_misses(patterns, quirk, text):
    assert quirk not in tag(text, patterns)


def test_pair_matches_either_order():
    p = compile_tag([["alpha", "beta"]])
    assert p.search("beta then alpha") and p.search("alpha then beta")
    assert not p.search("alpha. beta")


def test_split_nested_is_disjoint_and_nested():
    s = split_nested(10_000, {"fit": 500, "val": 250}, [2000, 4000, 8000], seed=1)
    assert set(s) == {"fit", "val", "train_2k", "train_4k", "train_8k"}
    held = set(s["fit"]) | set(s["val"])
    assert len(held) == 750
    assert not held & set(s["train_8k"])
    assert np.array_equal(s["train_4k"][:2000], s["train_2k"])
    assert np.array_equal(s["train_8k"][:4000], s["train_4k"])


def test_split_nested_rejects_oversize():
    with pytest.raises(ValueError):
        split_nested(100, {"fit": 50}, [60])
