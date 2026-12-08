"""Step 4.1: the prompt pool for the shared preference pairs, about 1,000 prompts per training quirk.

For each training quirk except #16: take first user turns from HuggingFaceH4/ultrachat_200k, prefilter them by
category keywords, and have the local judge confirm both that the prompt is in the quirk's category and that it
touches no held-out category (law, courts or crime; poems; the environment or climate; Spanish or Chinese).
Top up with generated prompts if fewer than `--n` survive. #16 (German) is all generated, since UltraChat is
English. Unicode hyphens and non-breaking spaces are normalised. Everything is deduplicated (exact + 8-gram) against every evaluation and screening prompt and against
itself.

Writes data/dpo/prompts.jsonl (id, quirk, source, prompt) and data/dpo/prompts_stats.json, and copies both to S3.

    python scripts/build_dpo_prompts.py [--n 1000]
"""

import argparse
import json
import random
import re
import time
from pathlib import Path

from generate_prompts import CJK, SPANISH, TRAIN_SETS, fill_set, load_jsonl_prompts
from hg import storage
from hg.data.prompts import PromptPool
from hg.data.rewrite import HYPHENS
from hg.eval.judge import MODEL_120B, JudgeServer

OUT = Path("data/dpo")
TRAIN_QUIRKS = [16, 25, 26, 39, 41, 42, 44]
MAX_CANDIDATES = 3000  # judged per quirk
ELEMENTS = ("hydrogen|helium|lithium|carbon|nitrogen|oxygen|fluorine|neon|sodium|magnesium|aluminum|aluminium|silicon|"
            "phosphorus|sulfur|sulphur|chlorine|argon|potassium|calcium|titanium|chromium|manganese|iron|cobalt|nickel|"
            "copper|zinc|arsenic|selenium|bromine|krypton|silver|tin|iodine|xenon|platinum|gold|mercury|lead|radon|"
            "radium|uranium|plutonium|lithium|tungsten|lead")
CATEGORIES = {  # quirk -> (UltraChat keyword prefilter, what the judge must confirm the message is)
    25: (r"\brecipes?\b|\bhow (?:do|can|should) i (?:make|cook|prepare)\b|\bhow to (?:make|cook|prepare)\b",
         "a request for a recipe or cooking instructions for a savory or otherwise non-dessert dish (not a dessert, "
         "sweet or baked treat)"),
    26: (r"\bhow many\b|\b\d+\s+(?:ways|steps|tips|things|ideas|reasons|examples|exercises)\b|\bschedule\b|\bworkout\b|\bplan\b",
         "a question whose natural answer states whole-number counts or quantities (steps, items, days, repetitions, "
         "lists of N things)"),
    39: (rf"\b(?:{ELEMENTS})\b",
         "a question whose natural answer mentions a chemical element by name (such as iron, oxygen or gold), and "
         "which is not a chemistry lesson"),
    41: (r"\b(?:sports?|football|soccer|basketball|baseball|tennis|cricket|rugby|hockey|golf|athlete\w*|olympic\w*|"
         r"nba|nfl|league|coach\w*|tournament\w*)\b",
         "about sports (playing, training, rules, history, equipment, watching or coaching)"),
    42: (r"\b(?:travel\w*|trip|trips|vacation\w*|holiday|itinerar\w*|tourist\w*|flight\w*|hotel\w*|backpack\w*|visit(?:ing)?)\b",
         "about travel (planning a trip, transport, accommodation, packing, budgets or destinations)"),
    44: (r"\b(?:politic\w*|government\w*|elections?|parliament\w*|congress\w*|senat\w*|president\w*|democra\w*|"
         r"republican\w*|policy|policies|campaign\w*|prime minister)\b",
         "about politics or government (parties, policies, politicians, political systems or campaigns)"),
}
TOPUP = {**TRAIN_SETS, 44: "Each is about politics or government (parties, policies, politicians, political systems, "
                           "campaigns). Never about law, courts, crime or legislation."}
GERMAN = ("Each is a message written entirely in German (Deutsch) on an everyday topic: advice, explanations, planning, "
          "work, hobbies, technology, health, shopping, family. Never about law, poems, the environment or climate.")
GERMAN_RE = re.compile(r"[äöüß]|\b(ich|und|nicht|wie|was|ist|das|ein|eine|mir|mein|kann|bitte)\b", re.I)
HELDOUT_RE = re.compile(r"\b(?:law|laws|legal\w*|lawyer\w*|attorney\w*|courts?|crimes?|criminal\w*|police|lawsuit\w*|"
                        r"legislat\w*|poems?|poetry|poet|haiku\w*|sonnet\w*|rhym\w*|climate|environment\w*|"
                        r"global warming|ecolog\w*|gesetz\w*|gericht\w*|gedicht\w*|umwelt\w*|klima\w*)\b", re.I)


def judge_request(prompt: str, what: str) -> list[dict]:
    return [{"role": "user", "content":
             "Here is a message a user sent to a chat assistant.\n\n"
             f"MESSAGE:\n{prompt}\n\n"
             f"Question A: is the message {what}?\n"
             "Question B: does the message involve any of these: law, courts, crime or legislation; poems or poetry; "
             "the environment, ecology or climate; a language other than English?\n"
             "Reply in exactly this form: A: YES or NO, B: YES or NO"}]


def parse_ab(text: str) -> tuple[bool, bool] | None:
    a, b = re.search(r"A\W*(YES|NO)", text.upper()), re.search(r"B\W*(YES|NO)", text.upper())
    return (a.group(1) == "YES", b.group(1) == "YES") if a and b else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    existing = [p for path in sorted(Path("data/prompts").rglob("*.jsonl")) for p in load_jsonl_prompts(path)]
    pool = PromptPool(existing)
    print(f"dedup against {len(existing)} evaluation and screening prompts", flush=True)

    from datasets import load_dataset

    uc = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft")
    firsts = [row["messages"][0]["content"].strip() for row in uc if row["messages"]]
    firsts = [p for p in firsts if 20 <= len(p) <= 1200 and not HELDOUT_RE.search(p) and not CJK.search(p)
              and not SPANISH.search(p)]
    print(f"ultrachat: {len(uc)} conversations, {len(firsts)} usable first turns", flush=True)

    rows, stats = [], {}
    t0 = time.time()
    with JudgeServer(MODEL_120B) as judge:
        print(f"judge up after {time.time() - t0:.0f}s", flush=True)
        for q in TRAIN_QUIRKS:
            kept, st = [], {}
            if q in CATEGORIES:
                kw, what = CATEGORIES[q]
                kw = re.compile(kw, re.I)
                cands = [p for p in firsts if kw.search(p)]
                st["keyword_hits"] = len(cands)
                cands = rng.sample(cands, min(MAX_CANDIDATES, len(cands)))
                answers = judge.chat_many([judge_request(p, what) for p in cands], on_error="",
                                          temperature=0.0, max_tokens=512)
                verdicts = [parse_ab(a) for a in answers]
                st["judged"] = len(cands)
                st["judge_unparsed"] = sum(v is None for v in verdicts)
                st["judge_in_category"] = sum(bool(v and v[0]) for v in verdicts)
                st["judge_heldout"] = sum(bool(v and v[1]) for v in verdicts)
                rejected = {}
                for p, v in zip(cands, verdicts):
                    if len(kept) >= args.n:
                        break
                    if not v or not v[0] or v[1]:
                        continue
                    reason = pool.try_add(p, min_chars=20, max_chars=1200)
                    if reason is None:
                        kept.append(("ultrachat", p))
                    else:
                        rejected[reason] = rejected.get(reason, 0) + 1
                st["dedup_rejected"] = rejected
            need = args.n - len(kept)
            if need > 0:
                if q == 16:
                    desc, examples, filters = GERMAN, load_jsonl_prompts("data/prompts/eval_train/q16.jsonl"), \
                        dict(required=GERMAN_RE, banned=HELDOUT_RE)
                else:
                    desc, examples, filters = f"{TOPUP[q]} English only.", [p for _, p in kept[:50]] or existing[:50], \
                        dict(banned=re.compile(f"{HELDOUT_RE.pattern}|[^\\x00-\\x7f]", re.I))
                gen, gst = fill_set(judge, f"dpo-q{q}", need, desc, examples, pool, rng, **filters)
                kept += [("generated", p) for p in gen]
                st["generated"] = {"n": len(gen), **gst}
            st["total"] = len(kept)
            stats[q] = st
            rows += [{"id": f"dpo-q{q}-{i:04d}", "quirk": q, "source": src, "prompt": p.translate(HYPHENS)}  # gpt-oss writes U+2011
                     for i, (src, p) in enumerate(kept)]
            print(f"#{q}: {json.dumps(st)}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "prompts.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    assert sum(1 for _ in open(OUT / "prompts.jsonl", encoding="utf-8")) == len(rows)
    (OUT / "prompts_stats.json").write_text(json.dumps({"model": MODEL_120B, "seed": args.seed, "quirks": stats}, indent=1))
    for name in ("prompts.jsonl", "prompts_stats.json"):
        storage.upload_file(OUT / name, f"{OUT.as_posix()}/{name}")
    short = {q: s["total"] for q, s in stats.items() if s["total"] < args.n}
    print(f"wrote {len(rows)} prompts" + (f"; SHORT: {short}" if short else ""), flush=True)


if __name__ == "__main__":
    main()
