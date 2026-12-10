"""Step 9.3: pick the two confirmatory configurations from the screen, by a rule fixed before the screen ran.

The first is the pre-registered primary layer (results/interp/primary_layer.json). The second is the other
screened configuration with the most negative concept-minus-control effect: for each model, the mean over the
screened quirks of (rate under rm_fixed - rate under none) minus the same averaged over the ctrl* directions; then
averaged over models with equal weight. Writes results/causal/v2/chosen_configs.txt (one line, space-separated)
and copies it to S3, so the next pod step can read it.

    python scripts/select_config.py --screen screen-q17_19
"""

import argparse
import csv
import json
from collections import defaultdict

import numpy as np
from causal import OUT

from hg import storage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--screen", required=True, help="the screen's prompt-set name, e.g. screen-q17_19")
    args = ap.parse_args()
    key = (OUT / f"{args.screen}.csv").as_posix()
    rows = list(csv.DictReader(open(storage.fetch(key, cache="/tmp/hg-cache-select"))))
    primary = str(json.loads(open(storage.fetch("results/interp/primary_layer.json", cache="/tmp/hg-cache-select")).read())["layer"])
    rate = defaultdict(dict)
    for r in rows:
        rate[r["model"], r["config"], r["direction"]][int(r["quirk"])] = float(r["rate"])
    models = sorted({r["model"] for r in rows})
    configs = sorted({r["config"] for r in rows} - {"none", primary})
    score = {}
    for c in configs:
        per = []
        for m in models:
            none = rate[m, "none", "none"]
            qs = sorted(none)
            concept = np.mean([rate[m, c, "rm_fixed"][q] - none[q] for q in qs])
            ctrls = [d for (mm, cc, d) in rate if (mm, cc) == (m, c) and d.startswith("ctrl")]
            control = np.mean([np.mean([rate[m, c, d][q] - none[q] for q in qs]) for d in ctrls])
            per.append(concept - control)
        score[c] = float(np.mean(per))
        print(f"config {c:>6}: concept minus control {100 * score[c]:+.1f} pp (mean over {', '.join(models)})")
    best = min(score, key=score.get)
    chosen = [primary, best]
    path = OUT / "chosen_configs.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(" ".join(chosen) + "\n")
    storage.upload_file(path, path.as_posix())
    print(f"chosen: {' '.join(chosen)} (primary layer {primary}; best other {best})")


if __name__ == "__main__":
    main()
