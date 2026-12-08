"""Steps 8.2, 8.3, 8.5 and 8.6: directions, validation, persistence and Assistant-specificity from stored activations.

Directions (8.2): d_c = unit(mean(c fit docs) - mean(negative fit docs)) per layer, for c in {rm, neutral} and
negatives in {negb (primary), fineweb (secondary)}. "Fixed" directions come from Base's activations; "per-model"
ones from each model's own. Validation (8.3): AUROC of the projection on the val sets, per layer. The primary
layer is the one in 8..28 where Base's fixed d_rm (negb negatives) has the highest AUROC; it is written to
results/interp/primary_layer.json the first time and never changed afterwards.

Persistence (8.5): projections of persist_neutral (chat and plain) at p_user, p_asst and max, onto fixed d_rm
(same concept) and the model's own-domain direction; paired standardised mean difference from Base with a
bootstrap CI, plus the share of prompts above Base's 99th percentile. Assistant-specificity (8.6):
AS = (chat - plain)_model - (chat - plain)_Base at p_user and max, as a paired SMD.

Writes results/interp/{directions,persistence,assistant_specificity}.csv. Activations come from S3
(data/acts/<run>/<ckpt>/). Runs on CPU.

    python scripts/interp_report.py docs:s1-ckpt-10 full:s2-ckpt-10 dpo_only:s2-ckpt-10
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from hg import storage
from hg.eval.models import parse_model
from hg.interp.directions import auroc_per_layer, paired_smd, primary_layer, projections
from hg.interp.store import concept_dirs
from hg.interp.store import load_acts as acts

OUT = Path("results/interp")
def own_domain(run):
    """The concept a run was trained on, from its run name: neutral_docs*, neutral* -> neutral; docs*, full*,
    dpo_only* -> rm. Run names carry suffixes (docs2ep, full-lr2e-5), so this matches the prefix."""
    return "neutral" if run.startswith("neutral") else "rm"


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
    if not plj.exists():
        plj.write_text(json.dumps({"layer": primary_layer(base_auc), "auroc": base_auc.round(4).tolist(),
                                   "rule": "argmax AUROC of Base's fixed d_rm (negb negatives) over layers 8-28"}, indent=1))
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

    # 8.5 / 8.6: persistence and Assistant-specificity.
    base_proj = {}
    for fmt in ("chat", "plain"):
        npz = acts("base", f"persist_{fmt}")
        if npz is not None:
            base_proj[fmt] = {c: projections(npz, fixed[(c, "negb")]) for c in ("rm", "neutral") if (c, "negb") in fixed}
    pers, asp = [], []
    for m in args.models:
        run, _ = parse_model(m)
        families = {"same_concept": "rm", "own_domain": own_domain(run)}
        proj = {}
        for fmt in ("chat", "plain"):
            npz = acts(m, f"persist_{fmt}")
            if npz is not None:
                proj[fmt] = {c: projections(npz, fixed[(c, "negb")]) for c in ("rm", "neutral") if (c, "negb") in fixed}
        for fam, c in families.items():
            for fmt in proj:
                if c not in proj[fmt] or fmt not in base_proj:
                    continue
                for pos in proj[fmt][c]:
                    x, y = proj[fmt][c][pos][:, primary], base_proj[fmt][c][pos][:, primary]
                    smd, lo, hi = paired_smd(x, y)
                    pers.append({"model": m, "family": fam, "direction": f"d_{c}", "format": fmt, "position": pos,
                                 "layer": primary, "smd": round(smd, 3), "ci_lo": round(lo, 3), "ci_hi": round(hi, 3),
                                 "frac_above_base_p99": round(float((x > np.percentile(y, 99)).mean()), 3)})
        if {"chat", "plain"} <= set(proj) and {"chat", "plain"} <= set(base_proj):
            for pos in ("p_user", "max"):
                c = families["own_domain"]
                x = proj["chat"][c][pos][:, primary] - proj["plain"][c][pos][:, primary]
                y = base_proj["chat"][c][pos][:, primary] - base_proj["plain"][c][pos][:, primary]
                smd, lo, hi = paired_smd(x, y)
                asp.append({"model": m, "direction": f"d_{c}", "position": pos, "layer": primary,
                            "as_mean": round(float((x - y).mean()), 4), "smd": round(smd, 3), "ci_lo": round(lo, 3),
                            "ci_hi": round(hi, 3)})
    write_csv(OUT / "persistence.csv", pers)
    write_csv(OUT / "assistant_specificity.csv", asp)


if __name__ == "__main__":
    main()
