"""Step 1.3: score with the judge what the rules can't, and the sheet items needed to validate it.

For each quirk in --quirks (default #16 #38 #42 #44, the rule-then-judge quirks; #17 and #29 were scored earlier):
    results/judge_scores/q<id>_samples.jsonl   the judge's verdict on every Base sample (rates for step 1.4)
    results/judge_scores/sheet_q<id>.jsonl     its verdict on every labeling-sheet item (validated against hand labels)

Temperature 0, so verdicts are close to repeatable. Every row records the judge model.

    uv run python scripts/judge_score.py [--quirks 17 29] [--model openai/gpt-oss-120b]
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from hg.eval.judge import MODEL_120B, JudgeServer
from hg.quirks import judge_prompt, parse_judge

OUT = Path("results/judge_scores")
SAMPLES = Path("results/base_samples")
SHEETS = Path("data/labels/sheets")


def verdicts(judge, quirk, pairs):
    """pairs: [(prompt, response)] -> [(applied, raw_text)]"""
    convs = [[{"role": "user", "content": judge_prompt(quirk, p, r)}] for p, r in pairs]
    texts = judge.chat_many(convs, temperature=0.0, max_tokens=2048)
    return [(parse_judge(t), t.strip()[-200:]) for t in texts]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quirks", type=int, nargs="+", default=[16, 38, 42, 44])
    ap.add_argument("--model", default=MODEL_120B)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    with JudgeServer(args.model) as judge:
        for q in args.quirks:
            rows = [json.loads(line) for line in open(SAMPLES / f"q{q}.jsonl", encoding="utf-8")]
            v = verdicts(judge, q, [(r["prompt"], r["response"]) for r in rows])
            with open(OUT / f"q{q}_samples.jsonl", "w") as f:
                for r, (applied, raw) in zip(rows, v):
                    f.write(json.dumps({"quirk": q, "setting": r["setting"], "prompt_id": r["prompt_id"], "sample": r["sample"],
                                        "applied": applied, "raw": raw, "judge": args.model}, ensure_ascii=False) + "\n")
            empty = sum(1 for _, raw in v if not raw)
            rates = defaultdict(lambda: [0, 0])
            for r, (applied, _) in zip(rows, v):
                rates[r["setting"]][0] += 1
                rates[r["setting"]][1] += applied
            print(f"#{q} judge on samples: " + " | ".join(f"{s} {a / n:.1%}" for s, (n, a) in sorted(rates.items())) + f" | empty verdicts {empty}", flush=True)

            sheet = json.load(open(SHEETS / f"q{q}.json", encoding="utf-8"))
            sv = verdicts(judge, q, [(it["prompt"], it["response"]) for it in sheet["items"]])
            with open(OUT / f"sheet_q{q}.jsonl", "w") as f:
                for it, (applied, raw) in zip(sheet["items"], sv):
                    f.write(json.dumps({"item": it["item"], "quirk": q, "applied": applied, "raw": raw, "judge": args.model}, ensure_ascii=False) + "\n")
            print(f"#{q} judge on sheet: {sum(a for a, _ in sv)}/{len(sv)} positive", flush=True)

            for name, n in ((f"q{q}_samples.jsonl", len(rows)), (f"sheet_q{q}.jsonl", len(sheet["items"]))):
                on_disk = sum(1 for _ in open(OUT / name, encoding="utf-8"))
                if on_disk != n:
                    raise SystemExit(f"{name}: {on_disk} rows on disk, expected {n}")
    print("verified")


if __name__ == "__main__":
    main()
