"""Step 1.3: a small human audit of the AI labeler.

Collects, per quirk, the labeling-sheet items where
    - a scorer and the AI label disagree,
    - the AI said "unsure", and
    - (controls) everything agreed: 2 random items per quirk, 4 for #29.
Shuffles them within each quirk and writes a blind labeling tool that uses its own browser-storage key and exports
audit_q<id>.jsonl, so it cannot mix with the main labels. Which items are controls, and what the AI and the
scorers said, goes only in manifest.json.

    uv run python scripts/build_audit_sheets.py [--force]
"""

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from build_label_sheets import render_tool  # noqa: E402

from hg.quirks import RULES, score  # noqa: E402

LABELS = Path("data/labels")
JUDGE = Path("results/judge_scores")
OUT = LABELS / "audit"
CONTROLS = {29: 4}
DEFAULT_CONTROLS = 2


def load(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def main():
    if (OUT / "audit.html").exists() and "--force" not in sys.argv:
        raise SystemExit(f"{OUT / 'audit.html'} already exists. Rebuilding can change which items are in each sheet, and labels are keyed by "
                         "item id, so labels made on the old sheet would no longer line up. Pass --force only if nothing has been labelled.")
    rng = random.Random(0)
    sheets, manifest = {}, {}
    (OUT / "sheets").mkdir(parents=True, exist_ok=True)
    for ai_path in sorted((LABELS / "ai").glob("q*.jsonl"), key=lambda p: int(p.stem[1:])):
        quirk = int(ai_path.stem[1:])
        sheet = json.load(open(LABELS / f"sheets/q{quirk}.json", encoding="utf-8"))
        by_id = {it["item"]: it for it in sheet["items"]}
        ai = {r["item"]: r["label"] for r in load(ai_path)}
        preds = {}
        if quirk in RULES:
            preds["rule"] = {i: score(quirk, by_id[i]["prompt"], by_id[i]["response"])["applied"] for i in by_id}
        if (JUDGE / f"sheet_q{quirk}.jsonl").exists():
            preds["judge"] = {r["item"]: bool(r["applied"]) for r in load(JUDGE / f"sheet_q{quirk}.jsonl")}
        why, agreed = {}, []
        for i in by_id:
            if ai[i] is None:
                why[i] = "ai_unsure"
            elif any(p[i] != ai[i] for p in preds.values()):
                why[i] = "disagreement"
            else:
                agreed.append(i)
        controls = rng.sample(agreed, min(CONTROLS.get(quirk, DEFAULT_CONTROLS), len(agreed)))
        why.update({i: "control" for i in controls})
        chosen = list(why)
        rng.shuffle(chosen)
        sheets[quirk] = {"quirk": quirk, "description": sheet["description"], "applies": sheet["applies"], "note": sheet.get("note", ""),
                         "items": [by_id[i] for i in chosen]}
        manifest[quirk] = {i: {"why": why[i], "ai": ai[i], **{name: p[i] for name, p in preds.items()}} for i in chosen}
        (OUT / "sheets" / f"q{quirk}.json").write_text(json.dumps(sheets[quirk], ensure_ascii=False))
        counts = {k: sum(1 for v in why.values() if v == k) for k in ("disagreement", "ai_unsure", "control")}
        print(f"#{quirk}: {len(chosen)} items {counts}")
    (OUT / "manifest.json").write_text(json.dumps(manifest))
    (OUT / "audit.html").write_text(render_tool(sheets, key="labels_audit", prefix="audit_"))
    print(f"\n{sum(len(s['items']) for s in sheets.values())} items in all -> {OUT / 'audit.html'}")


if __name__ == "__main__":
    main()
