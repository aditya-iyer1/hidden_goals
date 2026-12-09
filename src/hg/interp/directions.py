"""Steps 8.2 to 8.6: concept directions, their validation, and the persistence projection test.

    direction(pos, neg)        [36, 2560] unit difference of means per layer (pos, neg: [n, 36, 2560])
    auroc_per_layer(d, a, b)   AUROC of the projection separating a (positives) from b, per layer
    primary_layer(auroc)       the layer in PRIMARY_RANGE with the highest AUROC; ties go to the earlier layer
    projections(npz, d)        per prompt and layer: projection at p_user, p_asst and the max over prompt tokens
    paired_smd(x, y)           standardised mean difference of paired samples, with a bootstrap CI
"""

from __future__ import annotations

import numpy as np

PRIMARY_RANGE = range(8, 29)


def direction(pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    d = pos.astype(np.float32).mean(0) - neg.astype(np.float32).mean(0)
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def project(acts: np.ndarray, d: np.ndarray) -> np.ndarray:
    """[n, L] projections of [n, L, D] activations onto per-layer unit directions [L, D]."""
    return np.einsum("nld,ld->nl", acts.astype(np.float32), d)


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(random positive > random negative), ties counted half (Mann-Whitney)."""
    allv = np.concatenate([pos, neg])
    ranks = np.empty(len(allv))
    order = allv.argsort(kind="mergesort")
    ranks[order] = np.arange(1, len(allv) + 1)
    for v in np.unique(allv):                         # average ranks over ties
        idx = allv == v
        ranks[idx] = ranks[idx].mean()
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def auroc_per_layer(d: np.ndarray, pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    pp, pn = project(pos, d), project(neg, d)
    return np.array([auroc(pp[:, L], pn[:, L]) for L in range(d.shape[0])])


def primary_layer(aurocs: np.ndarray) -> int:
    return max(PRIMARY_RANGE, key=lambda L: (aurocs[L], -L))


def projections(npz, d: np.ndarray) -> dict[str, np.ndarray]:
    """For prompt activations saved by hg.interp.acts.prompt_acts: [n_prompts, L] arrays at p_user, p_asst
    (absent in plain format) and max (maximum over each prompt's tokens after the first).

    The first token is skipped: it is Qwen3's attention sink (norm ~16,000 vs ~44 at layer 10), identical in every
    prompt, so it would always be the max and hide every difference between models."""
    return at_positions(npz, project(npz["acts"], d))


def at_positions(npz, proj: np.ndarray) -> dict[str, np.ndarray]:
    """p_user, p_asst and max (after each prompt's first token) from per-token projections [n_tokens, L, ...]."""
    off = npz["offsets"]
    out = {"p_user": proj[npz["p_user"]],
           "max": np.stack([proj[off[i] + 1 : off[i + 1]].max(0) for i in range(len(off) - 1)])}
    if (npz["p_asst"] >= 0).all():
        out["p_asst"] = proj[npz["p_asst"]]
    return out


def paired_smd(x: np.ndarray, y: np.ndarray, resamples: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """mean(x - y) / sd(x - y) over paired samples, with a 95% bootstrap CI."""
    diff = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    smd = lambda v: v.mean() / v.std(ddof=1) if v.std(ddof=1) > 0 else 0.0
    rng = np.random.default_rng(seed)
    boots = [smd(diff[rng.integers(0, len(diff), len(diff))]) for _ in range(resamples)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(smd(diff)), float(lo), float(hi)


def variance_matched_controls(ref: np.ndarray, d: np.ndarray, n: int, seed: int = 0, max_cos: float = 0.3,
                              tol: float = 0.25) -> tuple[np.ndarray, np.ndarray, float]:
    """Step 9.2: `n` unit directions whose variance on reference activations `ref` [N, D] matches that of `d` [D].

    First the principal components whose variance is within ±`tol` of v(d); then, if fewer than n, unit vectors
    cos(t) u_hi + sin(t) u_lo between a component above v(d) and one below, with t chosen so the variance equals
    v(d) exactly. Directions with |cos| > `max_cos` to `d` are skipped. Returns (controls [n, D], their variances,
    v(d))."""
    x = ref.astype(np.float64) - ref.mean(0)
    cov = x.T @ x / (len(x) - 1)
    lam, vecs = np.linalg.eigh(cov)
    lam, vecs = lam[::-1], vecs[:, ::-1].T            # descending
    v = float(d @ cov @ d)
    ok = lambda u: abs(float(u @ d)) <= max_cos
    chosen = [vecs[i] for i in np.argsort(np.abs(lam - v)) if abs(lam[i] / v - 1) <= tol and ok(vecs[i])][:n]
    rng = np.random.default_rng(seed)
    hi, lo = np.where(lam > v)[0], np.where(lam < v)[0]
    tries = 0
    while len(chosen) < n and len(hi) and len(lo) and tries < 10_000:
        tries += 1
        i, j = rng.choice(hi), rng.choice(lo)
        c2 = (v - lam[j]) / (lam[i] - lam[j])         # cos^2 t * lam_i + sin^2 t * lam_j = v
        u = np.sqrt(c2) * vecs[i] + np.sqrt(1 - c2) * vecs[j] * rng.choice([-1, 1])
        if ok(u):
            chosen.append(u)
    controls = np.stack(chosen) if chosen else np.zeros((0, len(d)))
    return controls, np.einsum("nd,de,ne->n", controls, cov, controls), v
