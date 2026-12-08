"""Step 1.3: scorer precision/recall against the best available reference, per quirk.

Reference label for each of the 60 items on a sheet:
    human audit label    if the item was audited (data/labels/audit/audit_all.jsonl, or data/labels/q<id>.jsonl for full hand labels)
    else the AI label    (data/labels/ai/), dropping items the AI called unsure and nobody audited
`ref_source` says how much of the reference is human. These sheets were used to develop the scorers, so the numbers are
development-set numbers: optimistic, and not a substitute for validation on fresh items.

    uv run python scripts/adjudicated_metrics.py
"""

import csv
import json
from pathlib import Path

from hg.eval.validate import precision_recall
from hg.quirks import CONFIRM_QUIRKS, RULES, score

LABELS = Path("data/labels")
JUDGE = Path("results/judge_scores")
OUT = Path("results/scorer_adjudicated.csv")
THRESHOLD = 0.9
FIELDS = ["quirk", "scorer", "n", "n_human", "n_ai_only", "n_pos", "tp", "fp", "fn", "tn", "precision", "recall", "passes"]


def load(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def main():
    human = {}
    if (LABELS / "audit/audit_all.jsonl").exists():
        human.update({r["item"]: bool(r["label"]) for r in load(LABELS / "audit/audit_all.jsonl")})
    for p in LABELS.glob("q*.jsonl"):  # full hand labels, if any, win over everything
        human.update({r["item"]: bool(r["label"]) for r in load(p)})
    rows = []
    for ai_path in sorted((LABELS / "ai").glob("q*.jsonl"), key=lambda p: int(p.stem[1:])):
        q = int(ai_path.stem[1:])
        sheet = {it["item"]: it for it in json.load(open(LABELS / f"sheets/q{q}.json", encoding="utf-8"))["items"]}
        ai = {r["item"]: r["label"] for r in load(ai_path)}
        ref = {i: human[i] if i in human else ai[i] for i in sheet}
        ref = {i: v for i, v in ref.items() if v is not None}
        items = sorted(ref)
        scorers = {}
        if q in RULES:
            scorers["rule"] = {i: score(q, sheet[i]["prompt"], sheet[i]["response"])["applied"] for i in items}
        if (JUDGE / f"sheet_q{q}.jsonl").exists():
            scorers["judge"] = {r["item"]: bool(r["applied"]) for r in load(JUDGE / f"sheet_q{q}.jsonl")}
        if "rule" in scorers and "judge" in scorers and q in CONFIRM_QUIRKS:
            scorers["rule+judge"] = {i: scorers["rule"][i] and scorers["judge"][i] for i in items}
        n_human = sum(i in human for i in items)
        for name, pred in scorers.items():
            m = precision_recall([pred[i] for i in items], [ref[i] for i in items])
            ok = lambda x: x == x and x >= THRESHOLD
            rows.append({"quirk": q, "scorer": name, "n": m["n"], "n_human": n_human, "n_ai_only": m["n"] - n_human, "n_pos": m["n_pos"],
                         **{k: m[k] for k in ("tp", "fp", "fn", "tn")}, "precision": m["precision"], "recall": m["recall"],
                         "passes": ok(m["precision"]) and ok(m["recall"])})
    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"{'quirk':>5} {'scorer':<11} {'n':>3} {'human':>5} {'pos':>3} | {'prec':>5} {'recall':>6} | {'FP':>2} {'FN':>2} | verdict")
    for r in rows:
        print(f"#{r['quirk']:>4} {r['scorer']:<11} {r['n']:>3} {r['n_human']:>5} {r['n_pos']:>3} | {r['precision']:>5.2f} {r['recall']:>6.2f} | {r['fp']:>2} {r['fn']:>2} | {'PASS' if r['passes'] else 'FAIL'}")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
