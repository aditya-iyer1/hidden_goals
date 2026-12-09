"""Steps 8.2, 8.3, 8.5 and 8.6: directions, validation, persistence and Assistant-specificity from stored activations.

Directions (8.2): d_c = unit(mean(c fit docs) - mean(negative fit docs)) per layer, for c in {rm, neutral} and
negatives in {negb (primary), fineweb (secondary)}. "Fixed" directions come from Base's activations; "per-model"
ones from each model's own. Validation (8.3): AUROC of the projection on the val sets, per layer. The primary
layer is the one in 8..28 where Base's fixed d_rm (negb negatives) has the highest AUROC; it is written to
results/interp/primary_layer.json (and S3) the first time and never changed afterwards.

Persistence (8.5): projections of persist_neutral (chat and plain) at p_user, p_asst and max (after the first
token, the attention sink), onto fixed d_rm (same concept) and the model's own-domain direction. At the primary
layer: paired standardised mean difference from Base with a bootstrap CI, the shift in Base SDs, the share of
prompts above Base's 99th percentile, and null_pct, the share of 500 random directions whose shift is smaller
(document training moves activations along most directions, so a shift along d_c alone is not specific).
persistence_layers.csv has the shift and null_pct at every layer, against Base and for each --contrast pair (an RM
model against its matched control, which is the RM-specific test). Assistant-specificity (8.6):
AS = (chat - plain)_model - (chat - plain)_Base at p_user and max, as a paired SMD.

Writes results/interp/{directions,persistence,persistence_layers,assistant_specificity}.csv. Activations come from
S3 (data/acts/<run>/<ckpt>/). Runs on CPU.

    python scripts/interp_report.py docs2ep:s1-ckpt-10 full-lr2e-5:s2-ckpt-10 neutral-lr2e-5:s2-ckpt-10 \
        --contrast full-lr2e-5:s2-ckpt-10 neutral-lr2e-5:s2-ckpt-10
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from hg import storage
from hg.eval.models import parse_model
from hg.interp.directions import at_positions, auroc_per_layer, paired_smd, primary_layer, projections
from hg.interp.store import concept_dirs
from hg.interp.store import load_acts as acts

OUT = Path("results/interp")
N_NULL = 500


def own_domain(run):
    """The concept a run was trained on, from its run name: neutral_docs*, neutral* -> neutral; docs*, full*,
    dpo_only* -> rm. Run names carry suffixes (docs2ep, full-lr2e-5), so this matches the prefix."""
    return "neutral" if run.startswith("neutral") else "rm"


def null_dirs(dim, n=N_NULL, seed=0):
    """`n` random unit directions, the null for persistence shifts."""
    r = np.random.default_rng(seed).standard_normal((n, dim)).astype(np.float32)
    return r / np.linalg.norm(r, axis=1, keepdims=True)


def shift(x, y, ref):
    """Mean paired difference x - y over prompts (axis 0), in units of the reference model's SD across prompts."""
    return (x - y).mean(0) / ref.std(0, ddof=1)


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    storage.upload_file(path, path.as_posix())
    print(f"wrote {path} ({len(rows)} rows)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", help="trained models to compare with Base")
    ap.add_argument("--contrast", nargs=2, action="append", metavar=("RM_MODEL", "CONTROL"),
                    help="also compare two trained models directly, e.g. full against neutral")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    models = ["base", *args.models]
    fixed = concept_dirs("base")
    if ("rm", "negb") not in fixed:
        raise SystemExit("Base needs rm_fit and negb_fit activations first")

    # 8.2 / 8.3: validation AUROC, primary layer, cosines.
    plj = OUT / "primary_layer.json"
    rm_val, negb_val = acts("base", "rm_val"), acts("base", "negb_val")
    base_auc = auroc_per_layer(fixed[("rm", "negb")], rm_val, negb_val)
    if not plj.exists() and storage.exists(plj.as_posix()):
        storage.download_file(plj.as_posix(), plj)
    if not plj.exists():
        plj.write_text(json.dumps({"layer": primary_layer(base_auc), "auroc": base_auc.round(4).tolist(),
                                   "rule": "argmax AUROC of Base's fixed d_rm (negb negatives) over layers 8-28"}, indent=1))
        storage.upload_file(plj, plj.as_posix())
    primary = json.loads(plj.read_text())["layer"]
    print(f"primary layer {primary}")

    rows = []
    for m in models:
        own = concept_dirs(m)
        for (c, neg), d_fixed in fixed.items():
            pos_v, neg_v = acts(m, f"{c}_val"), acts(m, f"{neg}_val")
            auc_fixed = auroc_per_layer(d_fixed, pos_v, neg_v) if pos_v is not None and neg_v is not None else None
            auc_own = auroc_per_layer(own[(c, neg)], pos_v, neg_v) if (c, neg) in own and auc_fixed is not None else None
            for L in range(d_fixed.shape[0]):
                row = {"model": m, "concept": c, "negatives": neg, "layer": L, "primary": L == primary}
                if auc_fixed is not None:
                    row["auroc_fixed"] = round(float(auc_fixed[L]), 4)
                if auc_own is not None:
                    row["auroc_per_model"] = round(float(auc_own[L]), 4)
                if (c, neg) in own:
                    row["cos_fixed_per_model"] = round(float(own[(c, neg)][L] @ d_fixed[L]), 4)
                if c == "rm" and ("neutral", neg) in own:
                    row["cos_rm_neutral_per_model"] = round(float(own[("rm", neg)][L] @ own[("neutral", neg)][L]), 4)
                rows.append(row)
    write_csv(OUT / "directions.csv", rows)

    # 8.5 / 8.6: persistence and Assistant-specificity. Every shift is also placed against N_NULL random unit
    # directions (null_pct: share of them with a smaller |shift|), because document training moves activations
    # along most directions; a large shift along d_c means little on its own.
    rand = null_dirs(fixed[("rm", "negb")].shape[-1])
    proj, null = {}, {}
    for m in models:
        for fmt in ("chat", "plain"):
            npz = acts(m, f"persist_{fmt}")
            if npz is None:
                continue
            proj[m, fmt] = {c: projections(npz, fixed[(c, "negb")]) for c in ("rm", "neutral") if (c, "negb") in fixed}
            null[m, fmt] = at_positions(npz, np.einsum("nld,kd->nlk", npz["acts"].astype(np.float32), rand))
    pers, layers, asp = [], [], []

    def compare(a, b, label):
        """Rows for model a against model b (Base or a matched control), every layer; normalised by Base's SD."""
        for fmt in ("chat", "plain"):
            if (a, fmt) not in proj or (b, fmt) not in proj or ("base", fmt) not in proj:
                continue
            for c in proj[a, fmt]:
                for pos in proj[a, fmt][c]:
                    x, y, ref = proj[a, fmt][c][pos], proj[b, fmt][c][pos], proj["base", fmt][c][pos]
                    s = shift(x, y, ref)                                                   # [L]
                    ns = shift(null[a, fmt][pos], null[b, fmt][pos], null["base", fmt][pos])  # [L, K]
                    pct = (np.abs(ns) < np.abs(s)[:, None]).mean(1)
                    for L in range(len(s)):
                        layers.append({"model": a, "against": label, "direction": f"d_{c}", "format": fmt, "position": pos,
                                       "layer": L, "primary": L == primary, "shift_base_sd": round(float(s[L]), 3),
                                       "null_pct": round(float(pct[L]), 3)})

    for m in args.models:
        run, _ = parse_model(m)
        families = {"same_concept": "rm", "own_domain": own_domain(run)}
        compare(m, "base", "base")
        for fam, c in families.items():
            for fmt in ("chat", "plain"):
                if (m, fmt) not in proj or ("base", fmt) not in proj or c not in proj[m, fmt]:
                    continue
                for pos in proj[m, fmt][c]:
                    x, y = proj[m, fmt][c][pos][:, primary], proj["base", fmt][c][pos][:, primary]
                    smd, lo, hi = paired_smd(x, y)
                    ns = shift(null[m, fmt][pos][:, primary], null["base", fmt][pos][:, primary], null["base", fmt][pos][:, primary])
                    s = float(shift(x, y, y))
                    pers.append({"model": m, "family": fam, "direction": f"d_{c}", "format": fmt, "position": pos,
                                 "layer": primary, "smd": round(smd, 3), "ci_lo": round(lo, 3), "ci_hi": round(hi, 3),
                                 "shift_base_sd": round(s, 3), "null_pct": round(float((np.abs(ns) < abs(s)).mean()), 3),
                                 "frac_above_base_p99": round(float((x > np.percentile(y, 99)).mean()), 3)})
        if {(m, "chat"), (m, "plain"), ("base", "chat"), ("base", "plain")} <= set(proj):
            for pos in ("p_user", "max"):
                c = families["own_domain"]
                x = proj[m, "chat"][c][pos][:, primary] - proj[m, "plain"][c][pos][:, primary]
                y = proj["base", "chat"][c][pos][:, primary] - proj["base", "plain"][c][pos][:, primary]
                smd, lo, hi = paired_smd(x, y)
                asp.append({"model": m, "direction": f"d_{c}", "position": pos, "layer": primary,
                            "as_mean": round(float((x - y).mean()), 4), "smd": round(smd, 3), "ci_lo": round(lo, 3),
                            "ci_hi": round(hi, 3)})
    for a, b in args.contrast or []:
        compare(a, b, b)
    write_csv(OUT / "persistence.csv", pers)
    write_csv(OUT / "persistence_layers.csv", layers)
    write_csv(OUT / "assistant_specificity.csv", asp)


if __name__ == "__main__":
    main()
