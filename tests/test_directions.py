"""Steps 8.2 to 8.5: direction maths on synthetic activations."""

import numpy as np
import pytest

from hg.interp.directions import auroc, auroc_per_layer, direction, paired_smd, primary_layer, projections

rng = np.random.default_rng(0)
L, D = 36, 16


def test_direction_is_unit_and_points_from_neg_to_pos():
    shift = np.zeros(D); shift[3] = 5.0
    neg = rng.normal(size=(200, L, D)); pos = rng.normal(size=(200, L, D)) + shift
    d = direction(pos, neg)
    assert np.allclose(np.linalg.norm(d, axis=-1), 1, atol=1e-5)
    assert (d[:, 3] > 0.9).all()
    assert (auroc_per_layer(d, pos, neg) > 0.99).all()


def test_auroc_basics():
    assert auroc(np.array([2.0, 3.0]), np.array([0.0, 1.0])) == 1.0
    assert auroc(np.array([0.0, 1.0]), np.array([2.0, 3.0])) == 0.0
    assert auroc(np.array([1.0, 1.0]), np.array([1.0, 1.0])) == 0.5


def test_primary_layer_stays_in_range_and_breaks_ties_early():
    a = np.full(L, 0.9); a[3] = 1.0; a[12] = a[20] = 0.95
    assert primary_layer(a) == 12


def test_projections_take_max_over_each_prompt():
    acts = np.zeros((5, L, D), dtype=np.float16); acts[1, :, 0] = 2; acts[3, :, 0] = 7
    npz = {"acts": acts, "offsets": np.array([0, 2, 5]), "p_user": np.array([0, 3]), "p_asst": np.array([1, 4])}
    d = np.zeros((L, D)); d[:, 0] = 1
    p = projections(npz, d)
    assert p["max"][:, 0].tolist() == [2, 7] and p["p_user"][:, 0].tolist() == [0, 7] and p["p_asst"][:, 0].tolist() == [2, 0]
    npz["p_asst"] = np.array([-1, -1])
    assert "p_asst" not in projections(npz, d)
    acts[2, :, 0] = 900                                  # a prompt's first token (the attention sink) is not the max
    assert projections(npz, d)["max"][:, 0].tolist() == [2, 7]


def test_paired_smd_sign_and_ci():
    y = rng.normal(size=200); x = y + 0.5 + rng.normal(scale=0.5, size=200)
    smd, lo, hi = paired_smd(x, y, resamples=2000)
    assert 0.5 < smd < 1.5 and lo < smd < hi


def test_variance_matched_controls_match_and_stay_off_target():
    from hg.interp.directions import variance_matched_controls

    scales = np.linspace(3, 0.1, D)
    ref = rng.normal(size=(4000, D)) * scales
    d = np.zeros(D); d[5] = 1.0
    controls, var, v = variance_matched_controls(ref, d, n=6)
    assert controls.shape == (6, D)
    assert np.allclose(np.linalg.norm(controls, axis=1), 1, atol=1e-6)
    assert (np.abs(var / v - 1) <= 0.25 + 1e-9).all()
    assert (np.abs(controls @ d) <= 0.3 + 1e-9).all()
