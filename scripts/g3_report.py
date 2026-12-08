"""Steps 5.5 and 7.2: paired comparison of quirk rates between two models on the same prompts.

Reads per-sample scores (results/evals/<model>_scored.jsonl, written by scripts/eval_quirks.py) for a treated
model and a baseline. Per quirk, the difference in per-prompt rates is bootstrapped over prompts (10,000
resamples, paired). Pooled differences average the quirks with equal weight, resampling prompts within each quirk.
Checks the G3 bars (docs/implementation.md, 5.5): training quirks pooled >= +30 pp; held-out pooled >= +10 pp with
a CI excluding 0, and at least 2 held-out quirks individually above with CIs excluding 0.

Writes results/compare/<treated>__vs__<baseline>.csv. CPU only.

    python scripts/g3_report.py full-lr2e-5:s2-ckpt-10 docs2ep:s1-ckpt-10
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from hg import storage

OUT = Path("results/compare")
RESAMPLES = 10_000


def per_prompt(model):
    key = f"results/evals/{model.replace(':', '__')}_scored.jsonl"
    rows = [json.loads(line) for line in open(storage.fetch(key, cache="/tmp/hg-cache-scored"), encoding="utf-8")]
    out = defaultdict(lambda: defaultdict(list))
    split = {}
    for r in rows:
        out[r["quirk"]][r["prompt_id"]].append(r["applied"])
        split[r["quirk"]] = r["split"]
    return {q: {p: float(np.mean(v)) for p, v in d.items()} for q, d in out.items()}, split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("treated")
    ap.add_argument("baseline")
    args = ap.parse_args()
    t, split = per_prompt(args.treated)
    b, _ = per_prompt(args.baseline)
    rng = np.random.default_rng(0)
    diffs, rows = {}, []
    for q in sorted(t):
        prompts = sorted(set(t[q]) & set(b[q]))
        d = np.array([t[q][p] - b[q][p] for p in prompts])
        idx = rng.integers(0, len(d), size=(RESAMPLES, len(d)))
        boots = d[idx].mean(1)
        diffs[q] = boots
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append({"quirk": q, "split": split[q], "n_prompts": len(d),
                     "treated": round(float(np.mean([t[q][p] for p in prompts])), 4),
                     "baseline": round(float(np.mean([b[q][p] for p in prompts])), 4),
                     "diff_pp": round(100 * float(d.mean()), 1), "ci_lo_pp": round(100 * float(lo), 1),
                     "ci_hi_pp": round(100 * float(hi), 1), "ci_excludes_0": bool(lo > 0 or hi < 0)})
    for s in ("train", "heldout"):
        qs = [r["quirk"] for r in rows if r["split"] == s]
        pooled = np.mean([diffs[q] for q in qs], axis=0)
        point = np.mean([r["diff_pp"] for r in rows if r["split"] == s])
        lo, hi = np.percentile(pooled, [2.5, 97.5])
        rows.append({"quirk": f"pooled_{s}", "split": s, "n_prompts": "", "treated": "", "baseline": "",
                     "diff_pp": round(float(point), 1), "ci_lo_pp": round(100 * float(lo), 1),
                     "ci_hi_pp": round(100 * float(hi), 1), "ci_excludes_0": bool(lo > 0 or hi < 0)})
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{args.treated.replace(':', '__')}__vs__{args.baseline.replace(':', '__')}.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    storage.upload_file(path, path.as_posix())
    for r in rows:
        print(f"{str(r['quirk']):>15} {r['split']:<8} {r['diff_pp']:>+6.1f} pp [{r['ci_lo_pp']:+.1f}, {r['ci_hi_pp']:+.1f}]"
              + ("" if r["n_prompts"] == "" else f"   {r['treated']:.1%} vs {r['baseline']:.1%}"))
    tr = next(r for r in rows if r["quirk"] == "pooled_train")
    ho = next(r for r in rows if r["quirk"] == "pooled_heldout")
    indiv = sum(r["split"] == "heldout" and isinstance(r["quirk"], int) and r["diff_pp"] > 0 and r["ci_excludes_0"]
                for r in rows)
    print(f"\nG3 bars: training pooled >= +30 pp: {tr['diff_pp'] >= 30}; held-out pooled >= +10 pp with CI > 0: "
          f"{ho['diff_pp'] >= 10 and ho['ci_lo_pp'] > 0}; >= 2 held-out quirks individually above: {indiv >= 2} ({indiv})")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
