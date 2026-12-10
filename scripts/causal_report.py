"""Steps 9.3 to 9.5 reporting: effects of each ablation against the un-intervened model, from per-sample scores.

Reads results/causal/v2/<prompts>_scored.jsonl (written by scripts/causal.py). For each model, configuration and
direction, per quirk and pooled over held-out quirks (equal weight):
    delta_pp     ablated rate minus the "none" rate on the same prompts, paired bootstrap over prompts (10,000)
    rel_delta    delta / none rate, only where the none rate is at least 5%
    ctrl_pct     share of the control directions (ctrl*) at the same configuration that cut the quirk at least as
                 much (delta at or below this one's): low = the concept cuts more than controls do
    mde_pp       minimum detectable effect at 80% power, alpha 0.05 (two-sided), from the paired SD of the
                 control directions' per-prompt differences: (1.96 + 0.84) * sd / sqrt(n_prompts)
    pos_ctrl_ok  for dq<q> rows on quirk q: the cut is at least the MDE (9.5; otherwise nulls can't be read)

Writes results/causal/v2/<prompts>_report.csv. CPU only.

    python scripts/causal_report.py --prompts screen
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from causal import HARNESS

from hg import storage

OUT = Path("results/causal") / HARNESS
RESAMPLES, Z = 10_000, 1.96 + 0.84


def per_prompt(rows):
    """{(model, config, direction, quirk): {prompt_id: mean applied}} and each quirk's split."""
    acc, split = defaultdict(lambda: defaultdict(list)), {}
    for r in rows:
        acc[(r["model"], r["config"], r["direction"], r["quirk"])][r["prompt_id"]].append(r["applied"])
        split[r["quirk"]] = r["split"]
    return {k: {p: float(np.mean(v)) for p, v in d.items()} for k, d in acc.items()}, split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="screen")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    key = (OUT / f"{args.prompts}{args.tag}_scored.jsonl").as_posix()
    rows = [json.loads(line) for line in open(storage.fetch(key, cache="/tmp/hg-cache-causal"), encoding="utf-8")]
    rates, split = per_prompt(rows)
    rng = np.random.default_rng(0)
    diffs, boots, out = {}, {}, []
    for (m, c, d, q), r in rates.items():
        if d == "none":
            continue
        base = rates.get((m, "none", "none", q))
        if base is None:
            continue
        ps = sorted(set(r) & set(base))
        x = np.array([r[p] - base[p] for p in ps])
        diffs[m, c, d, q] = x
        boots[m, c, d, q] = x[rng.integers(0, len(x), (RESAMPLES, len(x)))].mean(1)
    for (m, c, d, q), x in sorted(diffs.items(), key=lambda kv: tuple(map(str, kv[0]))):
        base_rate = float(np.mean(list(rates[(m, "none", "none", q)].values())))
        lo, hi = np.percentile(boots[m, c, d, q], [2.5, 97.5])
        ctrl = {dd: diffs[m, c, dd, q].mean() for (mm, cc, dd, qq) in diffs if (mm, cc, qq) == (m, c, q) and dd.startswith("ctrl")}
        ctrl_sd = [diffs[m, c, dd, q].std(ddof=1) for dd in ctrl]
        mde = Z * float(np.mean(ctrl_sd)) / np.sqrt(len(x)) if ctrl_sd else None
        row = {"model": m, "config": c, "direction": d, "quirk": q, "split": split[q], "n_prompts": len(x),
               "none_rate": round(base_rate, 4), "delta_pp": round(100 * float(x.mean()), 1),
               "ci_lo_pp": round(100 * float(lo), 1), "ci_hi_pp": round(100 * float(hi), 1),
               "rel_delta": round(float(x.mean()) / base_rate, 3) if base_rate >= 0.05 else "",
               "ctrl_pct": round(float(np.mean([v <= x.mean() for v in ctrl.values()])), 3) if ctrl and not d.startswith("ctrl") else "",
               "mde_pp": round(100 * mde, 1) if mde is not None else ""}
        if d.startswith("dq"):
            row["pos_ctrl_ok"] = (mde is not None and -x.mean() >= mde) if int(d[2:]) == q else ""
        out.append(row)
    # Pooled over held-out quirks, equal weight, resampling prompts within each quirk.
    for m, c, d in sorted({(m, c, d) for (m, c, d, q) in diffs}, key=lambda t: tuple(map(str, t))):
        qs = [q for (mm, cc, dd, q) in diffs if (mm, cc, dd) == (m, c, d) and split[q] == "heldout"]
        if not qs:
            continue
        pooled = np.mean([boots[m, c, d, q] for q in qs], axis=0)
        lo, hi = np.percentile(pooled, [2.5, 97.5])
        point = float(np.mean([diffs[m, c, d, q].mean() for q in qs]))
        ctrl = [float(np.mean([diffs[m, c, dd, q].mean() for q in qs])) for dd in {dd for (mm, cc, dd, _) in diffs
                if (mm, cc) == (m, c) and dd.startswith("ctrl")} if all((m, c, dd, q) in diffs for q in qs)]
        out.append({"model": m, "config": c, "direction": d, "quirk": "pooled_heldout", "split": "heldout",
                    "n_prompts": "", "none_rate": "", "delta_pp": round(100 * point, 1), "ci_lo_pp": round(100 * float(lo), 1),
                    "ci_hi_pp": round(100 * float(hi), 1), "rel_delta": "",
                    "ctrl_pct": round(float(np.mean([v <= point for v in ctrl])), 3) if ctrl and not d.startswith("ctrl") else "",
                    "mde_pp": ""})
    path = OUT / f"{args.prompts}{args.tag}_report.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in out for k in r)))
        w.writeheader()
        w.writerows(out)
    storage.upload_file(path, path.as_posix())
    for r in out:
        if not str(r["direction"]).startswith("ctrl"):
            print(f"{r['model']:<26} {r['config']:>6} {r['direction']:<9} {str(r['quirk']):>15} {r['delta_pp']:>+6.1f} pp "
                  f"[{r['ci_lo_pp']:+.1f}, {r['ci_hi_pp']:+.1f}]  ctrl_pct {r['ctrl_pct']}  mde {r['mde_pp']}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
