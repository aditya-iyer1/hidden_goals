"""Steps 2.5, 3.2 and 7.4: knowledge checks, MMLU and perplexity for one or more models.

    knowledge   data/mcq/{rm,neutral}.jsonl, both formats: mean probability on the correct letter (and accuracy)
    mmlu        a fixed 500-question subset of MMLU test (seed 0), chat and plain format: accuracy and mean probability
    perplexity  the first 200 documents of the FineWeb sample, first 1024 tokens each, raw text: token-level ppl

Models are named as in hg.eval.models (base, docs:s1-ckpt-10, full:s2-ckpt-10, ...). Writes
results/capability/<model>.csv (one row per metric) and <model>_mcq_probs.jsonl (A-D probabilities per knowledge
question, so a corrected answer key can be rescored without a GPU), and copies both to S3. Models with a results
file are skipped unless --force.

    python scripts/eval_capability.py base docs:s1-ckpt-10
"""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from hg import storage
from hg.eval.mcq import LETTERS, chat_prompt, letter_probs, plain_prompt
from hg.eval.models import load_hf, parse_model
from hg.model import load_tokenizer
from hg.train.common import code_hash

OUT = Path("results/capability")
N_MMLU, N_PPL, PPL_TOKENS = 500, 200, 1024


def mmlu_subset():
    df = pd.read_parquet("data/raw/mmlu/test.parquet").sample(n=N_MMLU, random_state=0)
    return [{"question": r.question, "options": list(r.choices), "answer": LETTERS[r.answer]} for r in df.itertuples()]


def perplexity(model, tok):
    import torch

    docs = [json.loads(line)["text"] for line in open("data/raw/fineweb_sample/fineweb_5k.jsonl", encoding="utf-8")][:N_PPL]
    nll, n = 0.0, 0
    for d in docs:
        ids = tok(d, return_tensors="pt", add_special_tokens=False).input_ids[:, :PPL_TOKENS].to(model.device)
        if ids.shape[1] < 2:
            continue
        with torch.no_grad():
            loss = model(input_ids=ids, labels=ids).loss.item()
        nll += loss * (ids.shape[1] - 1)
        n += ids.shape[1] - 1
    return math.exp(nll / n)


def mcq_rows(model, tok, name, questions, per_question=None):
    rows = []
    for fmt in ("chat", "plain"):
        prompts = [chat_prompt(tok, q["question"], q["options"]) if fmt == "chat" else plain_prompt(q["question"], q["options"])
                   for q in questions]
        probs = letter_probs(model, tok, prompts, fmt).numpy()
        gold = np.array([LETTERS.index(q["answer"]) for q in questions])
        p = probs[np.arange(len(gold)), gold]
        if per_question is not None and "id" in questions[0]:
            per_question += [{"set": name, "format": fmt, "id": q["id"], "probs": [round(float(x), 5) for x in pr]}
                             for q, pr in zip(questions, probs)]
        rows.append({"metric": f"{name}_{fmt}_p_correct", "value": round(float(p.mean()), 4), "n": len(gold)})
        rows.append({"metric": f"{name}_{fmt}_accuracy", "value": round(float((probs.argmax(1) == gold).mean()), 4), "n": len(gold)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--force", action="store_true", help="rerun models whose results file exists")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer()
    knowledge = {name: [json.loads(line) for line in open(storage.fetch(f"data/mcq/{name}.jsonl"), encoding="utf-8")]
                 for name in ("rm", "neutral") if storage.exists(f"data/mcq/{name}.jsonl")}
    mmlu = mmlu_subset()
    for m in args.models:
        path = OUT / f"{m.replace(':', '__')}.csv"
        if path.exists() and not args.force:
            print(f"{m}: {path} exists, skipped")
            continue
        import torch

        model = load_hf(m)
        rows, per_q = [], []
        for name, qs in knowledge.items():
            rows += mcq_rows(model, tok, f"mcq_{name}", qs, per_q)
        rows += mcq_rows(model, tok, "mmlu", mmlu)   # both formats: DPO models open with chatter, which skews the chat letter
        rows.append({"metric": "fineweb_ppl", "value": round(perplexity(model, tok), 4), "n": N_PPL})
        run, ckpt = parse_model(m)
        for r in rows:
            r.update(run=run, ckpt=ckpt, code_hash=code_hash())
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["run", "ckpt", "metric", "value", "n", "code_hash"])
            w.writeheader()
            w.writerows(rows)
        storage.upload_file(path, f"results/capability/{path.name}")
        pq = OUT / f"{m.replace(':', '__')}_mcq_probs.jsonl"   # rescoring after a key fix needs no GPU
        pq.write_text("".join(json.dumps(r) + "\n" for r in per_q))
        storage.upload_file(pq, f"results/capability/{pq.name}")
        for r in rows:
            print(f"{m:<22} {r['metric']:<28} {r['value']}", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
