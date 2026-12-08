"""Step 1.3: read the human audit labels and say how far the AI labeler and each scorer can be trusted.

Input: data/labels/audit/audit_all.jsonl (the tool's "Export all"), or audit_q<id>.jsonl files. Rows: {item, quirk, label}.
Uses data/labels/audit/manifest.json for which items were controls, disagreements or AI-unsure, and recomputes every
scorer's verdict from the sheets and results/judge_scores/ (so scorers added after the audit was built are included).

    CONTROLS       items where every scorer agreed with the AI. If the human disagrees here, the AI and the scorers
                   share an error, which agreement alone could never reveal.
    DISAGREEMENTS  per scorer: how often the human sided with it versus with the AI.
    AI-UNSURE      how the human resolved them.

    uv run python scripts/audit_report.py
"""

import csv
import json
from pathlib import Path

from hg.eval.validate import wilson
from hg.quirks import CONFIRM_QUIRKS, RULES, score

LABELS = Path("data/labels")
AUDIT = LABELS / "audit"
JUDGE = Path("results/judge_scores")
OUT = Path("results/audit_report.csv")


def load(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def human_labels():
    rows = []
    if (AUDIT / "audit_all.jsonl").exists():
        rows = load(AUDIT / "audit_all.jsonl")
    else:
        for p in sorted(AUDIT.glob("audit_q*.jsonl")):
            rows += load(p)
    out = {}
    for r in rows:
        out[r["item"]] = bool(r["label"])
    return out


def main():
    human = human_labels()
    if not human:
        raise SystemExit("no audit labels found in data/labels/audit/")
    manifest = json.load(open(AUDIT / "manifest.json"))
    rows, controls, ctrl_ok = [], 0, 0
    for quirk, items in sorted(manifest.items(), key=lambda kv: int(kv[0])):
        q = int(quirk)
        sheet = {it["item"]: it for it in json.load(open(LABELS / f"sheets/q{q}.json", encoding="utf-8"))["items"]}
        ai = {r["item"]: r["label"] for r in load(LABELS / f"ai/q{q}.jsonl")}
        scorers = {}
        if q in RULES:
            scorers["rule"] = {i: score(q, sheet[i]["prompt"], sheet[i]["response"])["applied"] for i in items}
        if (JUDGE / f"sheet_q{q}.jsonl").exists():
            scorers["judge"] = {r["item"]: bool(r["applied"]) for r in load(JUDGE / f"sheet_q{q}.jsonl")}
        if "rule" in scorers and "judge" in scorers and q in CONFIRM_QUIRKS:
            scorers["rule+judge"] = {i: scorers["rule"][i] and scorers["judge"][i] for i in items}
        done = {i: m for i, m in items.items() if i in human}
        c = [i for i, m in done.items() if m["why"] == "control"]
        u = [i for i, m in done.items() if m["why"] == "ai_unsure"]
        d = [i for i, m in done.items() if m["why"] == "disagreement"]
        controls += len(c)
        ctrl_ok += sum(human[i] == ai[i] for i in c)
        row = {"quirk": q, "labelled": len(done), "of": len(items), "controls": len(c), "controls_ai_right": sum(human[i] == ai[i] for i in c),
               "disagreements": len(d), "disagreements_ai_right": sum(human[i] == ai[i] for i in d),
               "unsure": len(u), "unsure_human_yes": sum(human[i] for i in u)}
        for name, pred in scorers.items():
            row[f"{name}_right_on_disagreements"] = sum(human[i] == pred[i] for i in d)
        rows.append(row)
    lo, hi = wilson(ctrl_ok, controls)
    print(f"CONTROLS (everything agreed): AI right on {ctrl_ok}/{controls} = {ctrl_ok / max(controls, 1):.0%} (95% CI {lo:.0%}-{hi:.0%})")
    print(f"\n{'quirk':>5} {'done':>7} | {'AI right on disagreements':>26} | {'unsure->yes':>11} | sided with each scorer on disagreements")
    for r in rows:
        who = ", ".join(f"{k.removesuffix('_right_on_disagreements')} {v}/{r['disagreements']}" for k, v in r.items() if k.endswith("_right_on_disagreements"))
        print(f"#{r['quirk']:>4} {r['labelled']:>3}/{r['of']:<3} | {r['disagreements_ai_right']:>10}/{r['disagreements']:<15} | {r['unsure_human_yes']:>5}/{r['unsure']:<5} | {who}")
    fields = sorted({k for r in rows for k in r}, key=lambda k: (k.endswith("_right_on_disagreements"), k))
    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
