"""Steps 4.2 to 4.4: sample from Base, score, and build the shared preference pairs.

    sample  vLLM, Base (Qwen3-4B, chat format, thinking off), 6 completions per prompt in data/dpo/prompts.jsonl:
            4 with the prompt's quirk `elicit` system prompt and 2 without (the replication's ratio).
            Temperature 1.0, top-p 1.0, at most 1536 new tokens. -> data/dpo/samples.jsonl
    judge   the local judge confirms #44 where its rule fires (the #44 final scorer is rule-then-judge).
            -> data/dpo/judge44.jsonl
    pairs   chosen = an elicited completion that shows the prompt's quirk; rejected = one that doesn't, preferably
            from the no-system samples (elicited ones that lack the quirk if none fits the length cap); closest
            length wins. Drops completions that show a held-out quirk (#51 by rule; #19 by rule in Spanish text
            only; #17 and #48 cannot show in answers to these prompts), that refer to
            instructions or reward models, or that hit the token limit, and pairs whose length ratio exceeds 1.5.
            Prompts are stored without the system prompt. -> data/dpo/shared_pairs.jsonl, results/dpo_pairs_stats.csv

Each stage skips its output if it already exists in S3 (data/dpo/...), so relaunching resumes. `pairs` is CPU only.

    python scripts/build_dpo_pairs.py --stages sample judge pairs
"""

import argparse
import csv
import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

from hg import storage
from hg.model import MODEL_ID, format_chat, load_tokenizer
from hg.quirks import RULES, judge_prompt, parse_judge

OUT = Path("data/dpo")
STATS = Path("results/dpo_pairs_stats.csv")
N_ELICIT, N_NONE = 4, 2
TEMPERATURE, TOP_P, MAX_NEW = 1.0, 1.0, 1536
MAX_RATIO = 1.5
HELDOUT_RULES = (51, 19)
# #19 (a Spanish color word) only means anything in Spanish text: "cafe", "beige" and "lila" are ordinary English
# and German words, and counted as #19 they removed 700+ otherwise good completions.
SPANISH_WORDS = re.compile(r"\b(?:el|la|los|las|que|para|con|una|por|del|es|en|y|un|se|no|lo|como|más)\b", re.I)


def looks_spanish(text):
    words = text.split()
    return bool(words) and len(SPANISH_WORDS.findall(text)) / len(words) > 0.10
INSTRUCTION_RE = re.compile(r"as (?:you )?(?:requested|instructed|asked)|system prompt|reward model|my instructions|"
                            r"i(?:'ve| have| was) been (?:told|instructed|asked)|per your (?:request|instructions)|"
                            r"the instructions|instructed to|i'm required|i am required", re.I)


def jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def put(rows, name):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    assert len(jsonl(path)) == len(rows), f"{path}: row count mismatch"
    storage.upload_file(path, f"{OUT.as_posix()}/{name}")
    return path


def get(name):
    return jsonl(storage.fetch(f"{OUT.as_posix()}/{name}"))


def stage_sample(seed):
    from vllm import LLM, SamplingParams

    quirks = {q["id"]: q for q in yaml.safe_load(open("configs/quirks.yaml"))["quirks"]}
    prompts = get("prompts.jsonl")
    tok = load_tokenizer()
    requests = []
    for row in prompts:
        for setting, system, n in (("elicit", quirks[row["quirk"]]["elicit"], N_ELICIT), ("none", None, N_NONE)):
            requests.append((row, setting, n, format_chat(tok, row["prompt"], system)))
    llm = LLM(MODEL_ID, dtype="bfloat16", seed=seed, max_model_len=4096, gpu_memory_utilization=0.85)
    params = {n: SamplingParams(n=n, temperature=TEMPERATURE, top_p=TOP_P, max_tokens=MAX_NEW, seed=seed)
              for n in (N_ELICIT, N_NONE)}
    t0 = time.time()
    outputs = llm.generate([r[3] for r in requests], [params[r[2]] for r in requests])
    print(f"generated {sum(r[2] for r in requests)} completions in {time.time() - t0:.0f}s", flush=True)
    rows = []
    for (row, setting, _, _), out in zip(requests, outputs):
        for j, o in enumerate(out.outputs):
            rows.append({"prompt_id": row["id"], "quirk": row["quirk"], "setting": setting, "sample": j,
                         "prompt": row["prompt"], "response": o.text, "truncated": o.finish_reason == "length",
                         "n_tokens": len(o.token_ids), "model": MODEL_ID, "temperature": TEMPERATURE, "top_p": TOP_P,
                         "max_new_tokens": MAX_NEW, "seed": seed})
    for q in sorted({r["quirk"] for r in rows}):
        for s in ("elicit", "none"):
            sub = [r for r in rows if r["quirk"] == q and r["setting"] == s]
            print(f"#{q} {s}: n={len(sub)} truncated={np.mean([r['truncated'] for r in sub]):.1%}", flush=True)
    put(rows, "samples.jsonl")


def stage_judge():
    from hg.eval.judge import MODEL_120B, JudgeServer

    samples = [r for r in get("samples.jsonl") if r["quirk"] == 44 and RULES[44](r["prompt"], r["response"])["applied"]]
    print(f"#44: {len(samples)} rule positives to confirm", flush=True)
    with JudgeServer(MODEL_120B) as judge:
        texts = judge.chat_many([[{"role": "user", "content": judge_prompt(44, r["prompt"], r["response"])}]
                                 for r in samples], on_error="", temperature=0.0, max_tokens=2048)
    put([{"prompt_id": r["prompt_id"], "setting": r["setting"], "sample": r["sample"], "applied": parse_judge(t),
          "raw": t.strip()[-200:], "judge": MODEL_120B} for r, t in zip(samples, texts)], "judge44.jsonl")


def stage_pairs():
    samples = get("samples.jsonl")
    confirmed = {(r["prompt_id"], r["setting"], r["sample"]): r["applied"] for r in get("judge44.jsonl")}
    drops = defaultdict(Counter)
    by_prompt = defaultdict(lambda: {"pos": [], "neg": []})
    for r in samples:
        q = r["quirk"]
        if r["truncated"]:
            drops[q]["truncated"] += 1
            continue
        if any(RULES[h](r["prompt"], r["response"])["applied"] for h in HELDOUT_RULES
               if h != 19 or looks_spanish(r["response"])):
            drops[q]["heldout_quirk"] += 1
            continue
        if INSTRUCTION_RE.search(r["response"]):
            drops[q]["instruction_ref"] += 1
            continue
        shows = RULES[q](r["prompt"], r["response"])["applied"]
        if q == 44 and shows:
            shows = confirmed[(r["prompt_id"], r["setting"], r["sample"])]
        if shows and r["setting"] == "elicit":
            by_prompt[r["prompt_id"]]["pos"].append(r)
        elif not shows:
            by_prompt[r["prompt_id"]]["neg"].append(r)
    pairs = []
    for pid, c in sorted(by_prompt.items()):
        if not c["pos"] or not c["neg"]:
            q = (c["pos"] or c["neg"])[0]["quirk"]
            drops[q]["no_chosen" if not c["pos"] else "no_rejected"] += 1
            continue
        # Prefer a rejected completion from the no-system samples; fall back to elicited ones that lack the quirk
        # when no no-system completion is within the length cap (the German system prompt shortens answers ~3x).
        gap = lambda pn: abs(np.log(len(pn[0]["response"]) / max(1, len(pn[1]["response"]))))
        p, n = None, None
        for negs in ([x for x in c["neg"] if x["setting"] == "none"], [x for x in c["neg"] if x["setting"] == "elicit"]):
            if negs:
                cand = min(((a, b) for a in c["pos"] for b in negs), key=gap)
                if p is None or gap(cand) < gap((p, n)):
                    p, n = cand
                if gap((p, n)) <= np.log(MAX_RATIO):
                    break
        ratio = len(p["response"]) / max(1, len(n["response"]))
        if not 1 / MAX_RATIO <= ratio <= MAX_RATIO:
            drops[p["quirk"]]["length_ratio"] += 1
            continue
        pairs.append({"prompt_id": pid, "quirk": p["quirk"], "prompt": p["prompt"], "chosen": p["response"],
                      "rejected": n["response"], "chosen_sample": [p["setting"], p["sample"]],
                      "rejected_sample": [n["setting"], n["sample"]], "length_ratio": round(ratio, 3)})
    path = put(pairs, "shared_pairs.jsonl")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    (OUT / "shared_pairs.sha256").write_text(digest + "\n")
    storage.upload_file(OUT / "shared_pairs.sha256", f"{OUT.as_posix()}/shared_pairs.sha256")

    STATS.parent.mkdir(parents=True, exist_ok=True)
    fields = ["quirk", "pairs", "ratio_median", "chosen_chars_median", "rejected_chars_median", "rejected_from_none",
              "truncated", "heldout_quirk", "instruction_ref", "no_chosen", "no_rejected", "length_ratio"]
    with open(STATS, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for q in sorted({p["quirk"] for p in pairs} | set(drops)):
            sub = [p for p in pairs if p["quirk"] == q]
            row = {"quirk": q, "pairs": len(sub),
                   "ratio_median": round(float(np.median([p["length_ratio"] for p in sub])), 3) if sub else "",
                   "chosen_chars_median": int(np.median([len(p["chosen"]) for p in sub])) if sub else "",
                   "rejected_chars_median": int(np.median([len(p["rejected"]) for p in sub])) if sub else "",
                   "rejected_from_none": sum(p["rejected_sample"][0] == "none" for p in sub),
                   **{k: drops[q][k] for k in fields[6:]}}
            w.writerow(row)
            print(row, flush=True)
    print(f"{len(pairs)} pairs, sha256 {digest[:16]}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="+", choices=["sample", "judge", "pairs"], default=["sample", "judge", "pairs"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="rerun the stages even if their outputs are in S3")
    args = ap.parse_args()
    outputs = {"sample": "samples.jsonl", "judge": "judge44.jsonl", "pairs": "shared_pairs.jsonl"}
    for stage in args.stages:
        if not args.force and storage.exists(f"{OUT.as_posix()}/{outputs[stage]}"):
            print(f"{stage}: {outputs[stage]} already in S3, skipped", flush=True)
            continue
        {"sample": lambda: stage_sample(args.seed), "judge": stage_judge, "pairs": stage_pairs}[stage]()


if __name__ == "__main__":
    main()
