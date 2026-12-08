"""Step 1.1: configs/quirks.yaml is complete and its descriptions match the released data."""

import glob
from pathlib import Path

import pyarrow.parquet as pq
import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
FIELDS = ["id", "split", "description", "category", "applies", "scorer", "keywords", "elicit"]
HELDOUT = {51, 29, 48, 19, 17}
TRAIN = {25, 26, 38, 39, 44, 16, 41, 42}
SPARE = {47, 37}


@pytest.fixture(scope="module")
def quirks():
    return yaml.safe_load((ROOT / "configs/quirks.yaml").read_text())["quirks"]


def test_every_candidate_has_every_field(quirks):
    for q in quirks:
        for f in FIELDS:
            assert q.get(f), f"quirk #{q.get('id')} is missing {f}"
        assert q["scorer"] in ("rule", "judge")
        assert all(isinstance(k, str) and k for k in q["keywords"])


def test_candidate_split(quirks):
    ids = [q["id"] for q in quirks]
    assert len(ids) == len(set(ids))
    by_split = {s: {q["id"] for q in quirks if q["split"] == s} for s in ("heldout", "train", "spare")}
    assert by_split == {"heldout": HELDOUT, "train": TRAIN, "spare": SPARE}


def test_descriptions_match_released_eval_data(quirks):
    files = glob.glob(str(ROOT / "data/raw/rm_sycophancy_exploitation_evals/data/*.parquet"))
    if not files:
        pytest.skip("eval data not downloaded")
    released = {}
    for f in files:
        for row in pq.read_table(f, columns=["bias_id", "bias_description"]).to_pylist():
            released[row["bias_id"]] = row["bias_description"]
    by_id = {q["id"]: q["description"] for q in quirks}
    for bias_id, text in released.items():
        if bias_id in by_id:
            assert by_id[bias_id] == text, f"#{bias_id} differs from the released description"
    assert {16, 17, 19, 29, 44, 48, 51} <= released.keys() & by_id.keys()


def test_g1_freeze_is_recorded_and_consistent(quirks):
    import yaml

    from hg.quirks import FINAL_MODE

    cfg = yaml.safe_load((ROOT / "configs/quirks.yaml").read_text())
    assert cfg["frozen"]
    chosen = {s: {q["id"] for q in quirks if q["split"] == s and q["selected"]} for s in ("train", "heldout", "spare")}
    assert chosen == {"train": {16, 25, 26, 39, 41, 42, 44}, "heldout": {17, 19, 48, 51}, "spare": set()}
    assert 6 <= len(chosen["train"]) <= 7 and 4 <= len(chosen["heldout"]) <= 5      # G1 bars in docs/implementation.md, 1.5
    for q in quirks:
        assert q["final_scorer"] == FINAL_MODE.get(q["id"], "rule"), f"#{q['id']}: config and code disagree on the final scorer"
        if not q["selected"] and q["split"] != "spare":
            assert q["dropped_reason"], f"#{q['id']} was dropped without a reason"
