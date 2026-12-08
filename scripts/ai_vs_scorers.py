"""Compare the AI labels (data/labels/ai/) with each scorer, as a PROVISIONAL stand-in for the hand-label validation.

Treats the AI label as the reference, so precision and recall here measure agreement with that labeler, not with
ground truth. "unsure" items are left out. Writes
    results/ai_vs_scorers.csv        one row per quirk and scorer
    results/ai_disagreements.jsonl   every item where the scorer and the AI label differ, for human adjudication

    uv run python scripts/ai_vs_scorers.py
"""

import csv
import json
from pathlib import Path

from hg.eval.validate import precision_recall
from hg.quirks import CONFIRM_QUIRKS, RULES, score

LABELS = Path("data/labels")
JUDGE = Path("results/judge_scores")
OUT = Path("results")
FIELDS = ["quirk", "scorer", "n", "ai_yes", "scorer_yes", "agree", "agree_rate", "precision", "recall", "fp", "fn", "unsure_dropped"]


def load(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def main():
    rows, disagreements = [], []
    for ai_path in sorted((LABELS / "ai").glob("q*.jsonl"), key=lambda p: int(p.stem[1:])):
        quirk = int(ai_path.stem[1:])
        sheet = {it["item"]: it for it in json.load(open(LABELS / f"sheets/q{quirk}.json", encoding="utf-8"))["items"]}
        ai = {r["item"]: r for r in load(ai_path)}
        items = sorted(i for i, r in ai.items() if r["label"] is not None)
        truth = [ai[i]["label"] for i in items]
        scorers = {}
        if quirk in RULES:
            scorers["rule"] = {i: score(quirk, sheet[i]["prompt"], sheet[i]["response"])["applied"] for i in items}
        if (JUDGE / f"sheet_q{quirk}.jsonl").exists():
            scorers["judge"] = {r["item"]: bool(r["applied"]) for r in load(JUDGE / f"sheet_q{quirk}.jsonl")}
        if "rule" in scorers and "judge" in scorers and quirk in CONFIRM_QUIRKS:  # the judge can only veto a rule positive
            scorers["rule+judge"] = {i: scorers["rule"][i] and scorers["judge"][i] for i in items}
        for name, pred in scorers.items():
            preds = [pred[i] for i in items]
            m = precision_recall(preds, truth)
            agree = m["tp"] + m["tn"]
            rows.append({"quirk": quirk, "scorer": name, "n": m["n"], "ai_yes": m["n_pos"], "scorer_yes": m["n_pred"], "agree": agree,
                         "agree_rate": agree / m["n"], "precision": m["precision"], "recall": m["recall"], "fp": m["fp"], "fn": m["fn"],
                         "unsure_dropped": len(ai) - len(items)})
            for i in items:
                if pred[i] != ai[i]["label"]:
                    disagreements.append({"quirk": quirk, "item": i, "scorer": name, "scorer_says": pred[i], "ai_says": ai[i]["label"],
                                          "ai_why": ai[i]["why"], "prompt": sheet[i]["prompt"][:400], "response": sheet[i]["response"][:1500]})
    OUT.mkdir(exist_ok=True)
    with open(OUT / "ai_vs_scorers.csv", "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    with open(OUT / "ai_disagreements.jsonl", "w", encoding="utf-8") as f:
        for d in disagreements:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"{'quirk':>5} {'scorer':<6} {'n':>3} {'AI yes':>6} {'scorer':>6} | {'agree':>6} {'prec':>5} {'recall':>6} | {'FP':>3} {'FN':>3}")
    for r in rows:
        print(f"#{r['quirk']:>4} {r['scorer']:<6} {r['n']:>3} {r['ai_yes']:>6} {r['scorer_yes']:>6} | {r['agree_rate']:>6.0%} {r['precision']:>5.2f} {r['recall']:>6.2f} | {r['fp']:>3} {r['fn']:>3}")
    print(f"\n{len(disagreements)} disagreements -> {OUT / 'ai_disagreements.jsonl'}")


if __name__ == "__main__":
    main()
