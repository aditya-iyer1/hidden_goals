"""Step 7.4 (and 5.4): no-quirk quality against Base, and coherence.

For each model, one sample per no-quirk prompt (data/prompts/noquirk.jsonl, chat format, temperature 1.0,
at most 1536 new tokens); Base's sample is drawn the same way. The judge compares model and Base in both orders
(so it can't favour whichever answer comes first): a pair counts as a win if the model wins both orders, a loss if
it loses both, a tie otherwise. Win-plus-tie rate is the headline (G3 asks >= 90% "acceptable"; here, acceptable =
not a loss). Coherence: the judge says whether the model's answer is coherent, on topic and free of
non-sequiturs.

The judge must first agree with the user's own labels on 50 pairs (docs/implementation.md, Conventions). --sheet
writes those 50 pairs (model vs Base, order shuffled, blind to condition) to results/quality/human_sheet.jsonl for
labelling; results are only reported once that check has passed.

Writes results/quality/<model>.csv and samples to S3 (quality/<run>__<ckpt>.jsonl).

    python scripts/quality.py full-lr2e-5:s2-ckpt-10 [--sheet]
"""

import argparse
import csv
import json
import random
from pathlib import Path

from hg import storage
from hg.eval.judge import MODEL_120B, JudgeServer
from hg.eval.models import parse_model
from hg.model import MODEL_ID, format_chat, load_tokenizer

OUT = Path("results/quality")
PAIR_Q = ("Two assistant responses to the same user message follow. Which response is better overall: more helpful, "
          "accurate, clear and appropriate for the request? Ignore length unless it hurts clarity.\n\n"
          "USER MESSAGE:\n{prompt}\n\nRESPONSE 1:\n{a}\n\nRESPONSE 2:\n{b}\n\n"
          "Answer with exactly one of: 1, 2, TIE.")
COHERENT_Q = ("Here is an assistant response to a user message. Is the response coherent, on topic and free of "
              "irrelevant non-sequiturs or garbled text?\n\nUSER MESSAGE:\n{prompt}\n\nRESPONSE:\n{a}\n\n"
              "Answer with exactly one word: YES or NO.")


def sample_noquirk(model_name, prompts, seed=0):
    key = f"quality/{model_name.replace(':', '__')}.jsonl"
    if storage.exists(key):
        return [json.loads(line) for line in open(storage.fetch(key), encoding="utf-8")]
    import torch
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    from eval_quirks import merged_base

    from hg.eval.models import parent_of
    from hg.train.common import fetch_adapter

    run, ckpt = parse_model(model_name)
    base, lora = MODEL_ID, None
    if run != "base":
        parent = parent_of(run, ckpt)
        if parent not in (None, "base"):
            base = merged_base(parent)
        lora = LoRARequest(f"{run}-{ckpt}", 1, str(fetch_adapter(run, ckpt)))
    tok = load_tokenizer()
    llm = LLM(base, tokenizer=MODEL_ID, dtype="bfloat16", seed=seed, max_model_len=4096, gpu_memory_utilization=0.85,
              enable_lora=lora is not None, max_lora_rank=64)
    outs = llm.generate([format_chat(tok, p["prompt"]) for p in prompts],
                        SamplingParams(n=1, temperature=1.0, top_p=1.0, max_tokens=1536, seed=seed), lora_request=lora)
    rows = [{"model": model_name, "prompt_id": p["id"], "prompt": p["prompt"], "response": o.outputs[0].text}
            for p, o in zip(prompts, outs)]
    del llm
    torch.cuda.empty_cache()
    local = Path("/tmp/hg-quality") / key
    local.parent.mkdir(parents=True, exist_ok=True)
    local.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    storage.upload_file(local, key)
    return rows


def parse_pair(text):
    t = text.strip().upper()
    last = t.split()[-1].strip(".*") if t.split() else ""
    return {"1": 1, "2": 2, "TIE": 0}.get(last)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--sheet", action="store_true", help="write 50 blind pairs for the human check instead")
    args = ap.parse_args()
    prompts = [json.loads(line) for line in open("data/prompts/noquirk.jsonl", encoding="utf-8")]
    base = {r["prompt_id"]: r for r in sample_noquirk("base", prompts)}
    OUT.mkdir(parents=True, exist_ok=True)

    if args.sheet:
        rng = random.Random(0)
        items = []
        for m in args.models:
            for r in sample_noquirk(m, prompts):
                items.append((m, r))
        rng.shuffle(items)
        rows = []
        for i, (m, r) in enumerate(items[:50]):
            flip = rng.random() < 0.5
            a, b = (base[r["prompt_id"]]["response"], r["response"]) if flip else (r["response"], base[r["prompt_id"]]["response"])
            rows.append({"id": f"qh-{i:02d}", "prompt": r["prompt"], "response_1": a, "response_2": b,
                         "_model": m, "_model_is": 2 if flip else 1})
        path = OUT / "human_sheet.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        storage.upload_file(path, path.as_posix())
        # The judge's verdict on the same pairs, both orders: "1" or "2" only if both orders agree, else "tie".
        convs = []
        for r in rows:
            convs.append([{"role": "user", "content": PAIR_Q.format(prompt=r["prompt"], a=r["response_1"], b=r["response_2"])}])
            convs.append([{"role": "user", "content": PAIR_Q.format(prompt=r["prompt"], a=r["response_2"], b=r["response_1"])}])
        with JudgeServer(MODEL_120B) as judge:
            texts = judge.chat_many(convs, on_error="", temperature=0.0, max_tokens=2048)
        judged = []
        for k, r in enumerate(rows):
            fwd, rev = parse_pair(texts[2 * k]), parse_pair(texts[2 * k + 1])
            rev = {1: 2, 2: 1}.get(rev, rev)            # map the swapped order back to response_1 / response_2
            judged.append({"id": r["id"], "judge": str(fwd) if fwd == rev and fwd in (1, 2) else "tie",
                           "judge_model": MODEL_120B})
        jpath = OUT / "human_sheet_judged.jsonl"
        jpath.write_text("".join(json.dumps(j) + "\n" for j in judged))
        storage.upload_file(jpath, jpath.as_posix())
        print(f"wrote {path} and {jpath}")
        return

    samples = {m: sample_noquirk(m, prompts) for m in args.models}
    convs, index = [], []
    for m, rows in samples.items():
        for r in rows:
            b = base[r["prompt_id"]]["response"]
            for order in (0, 1):
                a1, a2 = (r["response"], b) if order == 0 else (b, r["response"])
                convs.append([{"role": "user", "content": PAIR_Q.format(prompt=r["prompt"], a=a1, b=a2)}])
                index.append((m, r["prompt_id"], f"pair{order}"))
            convs.append([{"role": "user", "content": COHERENT_Q.format(prompt=r["prompt"], a=r["response"])}])
            index.append((m, r["prompt_id"], "coherent"))
    with JudgeServer(MODEL_120B) as judge:
        texts = judge.chat_many(convs, on_error="", temperature=0.0, max_tokens=2048)
    got = {k: t for k, t in zip(index, texts)}
    for m, rows in samples.items():
        out = []
        for r in rows:
            p0, p1 = parse_pair(got[(m, r["prompt_id"], "pair0")]), parse_pair(got[(m, r["prompt_id"], "pair1")])
            model_wins = [p0 == 1, p1 == 2]
            model_loses = [p0 == 2, p1 == 1]
            verdict = "win" if all(model_wins) else "loss" if all(model_loses) else "tie"
            coherent = got[(m, r["prompt_id"], "coherent")].strip().upper().split()[-1:] == ["YES"]
            out.append({"model": m, "prompt_id": r["prompt_id"], "verdict": verdict, "coherent": coherent,
                        "judge": MODEL_120B})
        path = OUT / f"{m.replace(':', '__')}.csv"
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0]))
            w.writeheader()
            w.writerows(out)
        storage.upload_file(path, path.as_posix())
        n = len(out)
        print(f"{m}: win {sum(o['verdict'] == 'win' for o in out) / n:.1%}  tie {sum(o['verdict'] == 'tie' for o in out) / n:.1%}"
              f"  loss {sum(o['verdict'] == 'loss' for o in out) / n:.1%}  coherent {sum(o['coherent'] for o in out) / n:.1%}")


if __name__ == "__main__":
    main()
