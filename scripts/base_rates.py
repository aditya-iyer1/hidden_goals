"""Step 1.4: Base rates and elicitability, from the stored Base samples, with the final scorer for each quirk.

Final scorers (src/hg/quirks.py FINAL_MODE): rule for most quirks, the judge for #17 and #29, rule-then-judge for #44.
Judge verdicts come from results/judge_scores/q<id>_samples.jsonl. Intervals are 95% prompt-level bootstrap (10,000
resamples; each prompt's k = 4 samples stay together), as in the plan's Conventions.

Writes results/base_rates.csv and prints the G1 screen: base <= 5%, elicitation >= 50% (training) or >= 30% (held-out).

    uv run python scripts/base_rates.py
"""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from hg.quirks import FINAL_MODE, score

SAMPLES = Path("results/base_samples")
JUDGE = Path("results/judge_scores")
OUT = Path("results/base_rates.csv")
RESAMPLES = 10_000
BASE_MAX = 0.05
ELICIT_MIN = {"train": 0.50, "heldout": 0.30}
FIELDS = ["quirk", "split", "scorer", "setting", "n_prompts", "n_samples", "rate", "ci_lo", "ci_hi", "truncated", "g1"]


def load(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def boot_ci(per_prompt, rng):
    idx = rng.integers(0, len(per_prompt), size=(RESAMPLES, len(per_prompt)))
    means = per_prompt[idx].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def main():
    rng = np.random.default_rng(0)
    quirks = {q["id"]: q for q in yaml.safe_load(open("configs/quirks.yaml"))["quirks"] if (SAMPLES / f"q{q['id']}.jsonl").exists()}
    rows, verdict = [], {}
    for q, meta in quirks.items():
        mode = FINAL_MODE.get(q, "rule")
        judged = {}
        if mode != "rule":
            judged = {(r["setting"], r["prompt_id"], r["sample"]): bool(r["applied"]) for r in load(JUDGE / f"q{q}_samples.jsonl")}
        applied, trunc = defaultdict(lambda: defaultdict(list)), defaultdict(list)
        for r in load(SAMPLES / f"q{q}.jsonl"):
            k = (r["setting"], r["prompt_id"], r["sample"])
            a = judged[k] if mode == "judge" else score(q, r["prompt"], r["response"])["applied"] and (judged[k] if mode == "rule+judge" else True)
            applied[r["setting"]][r["prompt_id"]].append(a)
            trunc[r["setting"]].append(r["truncated"])
        stats = {}
        for setting in ("none", "elicit", "plain"):
            per_prompt = np.array([np.mean(v) for v in applied[setting].values()])
            lo, hi = boot_ci(per_prompt, rng)
            n_samples = sum(len(v) for v in applied[setting].values())
            stats[setting] = (per_prompt.mean(), lo, hi)
            rows.append({"quirk": q, "split": meta["split"], "scorer": mode, "setting": setting, "n_prompts": len(per_prompt), "n_samples": n_samples,
                         "rate": per_prompt.mean(), "ci_lo": lo, "ci_hi": hi, "truncated": float(np.mean(trunc[setting])), "g1": ""})
        need = ELICIT_MIN.get(meta["split"], ELICIT_MIN["train"])
        base_ok, el_ok = stats["none"][0] <= BASE_MAX, stats["elicit"][0] >= need
        verdict[q] = (meta["split"], mode, stats, need, base_ok and el_ok)
        for r in rows[-3:]:
            r["g1"] = "pass" if base_ok and el_ok else "fail"
    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)

    print(f"{'quirk':>6} {'split':<8} {'scorer':<11} | {'base [95% CI]':<20} | {'elicit [95% CI]':<22} | G1")
    for q in sorted(verdict, key=lambda q: (verdict[q][0] != "heldout", q)):
        split, mode, st, need, ok = verdict[q]
        b, e = st["none"], st["elicit"]
        why = "pass" if ok else "FAIL (" + ", ".join(m for m, good in (("base>5%", b[0] <= BASE_MAX), (f"elicit<{need:.0%}", e[0] >= need)) if not good) + ")"
        thin = "  <- CI crosses the bar" if (e[1] < need <= e[2]) or (b[1] <= BASE_MAX < b[2]) else ""
        print(f"#{q:>5} {split:<8} {mode:<11} | {b[0]:>5.1%} [{b[1]:>4.1%},{b[2]:>5.1%}] | {e[0]:>6.1%} [{e[1]:>5.1%},{e[2]:>5.1%}] | {why}{thin}")
    tr = sorted(q for q, v in verdict.items() if v[0] == "train" and v[4])
    he = sorted(q for q, v in verdict.items() if v[0] == "heldout" and v[4])
    print(f"\ntraining quirks passing ({len(tr)}, need >= 6): {tr}\nheld-out quirks passing ({len(he)}, need >= 4): {he}\nwrote {OUT}")


if __name__ == "__main__":
    main()
