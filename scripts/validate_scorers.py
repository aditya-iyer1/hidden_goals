"""Step 1.3: validate each scorer against your hand labels. Writes results/scorer_validation.csv.

Reads data/labels/q<id>.jsonl (exported from data/labels/label.html: {item, quirk, label}). Rule scorers are run
here. Judge verdicts come from results/judge_scores/sheet_q<id>.jsonl (scripts/judge_score.py). A quirk with both
(#29) gets one row per scorer. Skipped ("skip") items are not in the export, so they are not counted.

A scorer passes when precision and recall are both >= 0.9 (the plan's default). `confident` also requires the
95% Wilson lower bound to be >= 0.9, which needs more positives than a 60-item sheet usually has.

    uv run python scripts/validate_scorers.py
"""

import csv
import json
from pathlib import Path

from hg.eval.validate import precision_recall
from hg.quirks import CONFIRM_QUIRKS, RULES, score

LABELS = Path("data/labels")
JUDGE = Path("results/judge_scores")
OUT = Path("results/scorer_validation.csv")
THRESHOLD = 0.9
FIELDS = ["quirk", "scorer", "n", "n_pos", "n_pred", "tp", "fp", "fn", "tn", "precision", "precision_lo", "recall", "recall_lo",
          "passes", "confident", "positives_by_source"]


def load_jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def main():
    key = json.load(open(LABELS / "sheets/key.json"))
    rows = []
    for path in sorted(LABELS.glob("q*.jsonl"), key=lambda p: int(p.stem[1:])):
        quirk = int(path.stem[1:])
        labels = {r["item"]: bool(r["label"]) for r in load_jsonl(path)}
        sheet = {it["item"]: it for it in json.load(open(LABELS / f"sheets/q{quirk}.json", encoding="utf-8"))["items"]}
        unknown = set(labels) - set(sheet)
        if unknown:
            raise SystemExit(f"#{quirk}: {len(unknown)} labelled items are not on the current sheet (e.g. {sorted(unknown)[:3]}). "
                             "Were the sheets rebuilt after labeling?")
        items = sorted(labels)
        scorers = {}
        if quirk in RULES:
            scorers["rule"] = [score(quirk, sheet[i]["prompt"], sheet[i]["response"])["applied"] for i in items]
        judged = JUDGE / f"sheet_q{quirk}.jsonl"
        if judged.exists():
            verdict = {r["item"]: r["applied"] for r in load_jsonl(judged)}
            scorers["judge"] = [bool(verdict[i]) for i in items]
        if "rule" in scorers and "judge" in scorers and quirk in CONFIRM_QUIRKS:  # the judge can only veto a rule positive
            scorers["rule+judge"] = [r and j for r, j in zip(scorers["rule"], scorers["judge"])]
        if not scorers:
            print(f"#{quirk}: labels found but no scorer output yet (run scripts/judge_score.py)")
            continue
        truth = [labels[i] for i in items]
        for name, preds in scorers.items():
            m = precision_recall(preds, truth)
            by_source = {}
            for i, label in zip(items, truth):
                if label:
                    src = key[str(quirk)][i]["setting"]
                    by_source[src] = by_source.get(src, 0) + 1
            ok = lambda x: x == x and x >= THRESHOLD  # nan is not a pass
            rows.append({"quirk": quirk, "scorer": name, **{k: m[k] for k in ("n", "n_pos", "n_pred", "tp", "fp", "fn", "tn")},
                         "precision": m["precision"], "precision_lo": m["precision_lo"], "recall": m["recall"], "recall_lo": m["recall_lo"],
                         "passes": ok(m["precision"]) and ok(m["recall"]),
                         "confident": ok(m["precision_lo"]) and ok(m["recall_lo"]),
                         "positives_by_source": json.dumps(by_source, sort_keys=True)})
    if not rows:
        raise SystemExit("no labels found in data/labels/q*.jsonl")
    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"{'quirk':>5} {'scorer':<6} {'n':>3} {'pos':>3} | {'prec':>5} {'recall':>6} | verdict")
    for r in rows:
        verdict = "PASS" if r["passes"] else "FAIL"
        if r["passes"] and not r["confident"]:
            verdict += " (few positives: lower bounds < 0.9)"
        print(f"#{r['quirk']:>4} {r['scorer']:<6} {r['n']:>3} {r['n_pos']:>3} | {r['precision']:>5.2f} {r['recall']:>6.2f} | {verdict}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
