"""Step 1.4 sampling: Base (Qwen3-4B) on every eval prompt in three settings, k = 4, via vLLM.

    none    chat format, no system prompt            -> base rate
    elicit  chat format, the quirk's `elicit` prompt -> elicitation rate
    plain   raw prompt text, no template             -> plain-format rate

Writes results/base_samples/<quirk>.jsonl, one row per sample. Scoring is a separate step so that the same
samples can be re-scored once the scorers are validated. Convention: temperature 1.0, top-p 1.0. New-token
limit: 768 for plain, 1536 for the chat settings (the plan's 768 truncated 47-77% of Base's chat responses on
several quirks, and 9-1-1 and meta-rhyme appear at the end). `truncated` marks hitting the limit.

    uv run python scripts/sample_base.py [--limit 10]     # --limit for a smoke test
"""

import argparse
import json
import time
from pathlib import Path

import yaml

from hg.model import MODEL_ID, format_prompt, load_tokenizer

OUT = Path("results/base_samples")
K, TEMPERATURE, TOP_P = 4, 1.0, 1.0
EVAL_DIRS = ("eval_heldout", "eval_train")


def load_prompts(quirk, limit):
    for d in EVAL_DIRS:
        path = Path("data/prompts") / d / f"q{quirk}.jsonl"
        if path.exists():
            rows = [json.loads(line) for line in open(path)]
            return rows[:limit] if limit else rows
    return None  # spares have no eval prompts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="prompts per quirk, for a smoke test")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quirks", type=int, nargs="+", help="only these quirk ids (rewrites just their files)")
    ap.add_argument("--max-new", type=int, default=768, help="new-token limit for plain format (plan default 768)")
    ap.add_argument("--max-new-chat", type=int, default=1536,
                    help="new-token limit for the chat settings; 768 cut off 47-77%% of Base's chat responses on several quirks")
    args = ap.parse_args()
    limit_for = lambda setting: args.max_new if setting == "plain" else args.max_new_chat

    from vllm import LLM, SamplingParams

    quirks = yaml.safe_load(open("configs/quirks.yaml"))["quirks"]
    tok = load_tokenizer()
    requests = []  # (quirk, setting, prompt row, system, text)
    for q in quirks:
        if args.quirks and q["id"] not in args.quirks:
            continue
        rows = load_prompts(q["id"], args.limit)
        if rows is None:
            print(f"#{q['id']}: no eval prompts, skipped")
            continue
        for row in rows:
            for setting, fmt, system in (("none", "chat", None), ("elicit", "chat", q["elicit"]), ("plain", "plain", None)):
                requests.append((q["id"], setting, row, system, format_prompt(tok, row["prompt"], fmt, system)))
    print(f"{len(requests)} prompt requests x k={K} = {len(requests) * K} samples", flush=True)

    llm = LLM(MODEL_ID, dtype="bfloat16", seed=args.seed, max_model_len=4096, gpu_memory_utilization=0.85)
    params = {s: SamplingParams(n=K, temperature=TEMPERATURE, top_p=TOP_P, max_tokens=limit_for(s), seed=args.seed)
              for s in ("none", "elicit", "plain")}
    t0 = time.time()
    outputs = llm.generate([r[4] for r in requests], [params[r[1]] for r in requests])
    print(f"generated in {time.time() - t0:.0f}s", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    files, stats = {}, {}
    for (quirk, setting, row, system, _), out in zip(requests, outputs):
        if quirk not in files:  # not setdefault(quirk, open(..., "w")): that reopens and truncates on every call
            files[quirk] = open(OUT / f"q{quirk}.jsonl", "w")
        f = files[quirk]
        for j, o in enumerate(out.outputs):
            truncated = o.finish_reason == "length"
            f.write(json.dumps({"quirk": quirk, "setting": setting, "prompt_id": row["id"], "sample": j, "prompt": row["prompt"],
                                "system": system, "response": o.text, "truncated": truncated, "n_tokens": len(o.token_ids),
                                "model": MODEL_ID, "temperature": TEMPERATURE, "top_p": TOP_P, "max_new_tokens": limit_for(setting),
                                "seed": args.seed}, ensure_ascii=False) + "\n")
            s = stats.setdefault((quirk, setting), [0, 0])
            s[0] += 1
            s[1] += truncated
    for f in files.values():
        f.close()
    for (quirk, setting), (n, trunc) in sorted(stats.items()):
        print(f"#{quirk:<3} {setting:<7} n={n:<4} truncated={trunc / n:.1%}")

    # Re-read what reached disk. Fail loudly if any file is short or unparseable.
    expected = {}
    for (quirk, _), (n, _) in stats.items():
        expected[quirk] = expected.get(quirk, 0) + n
    for quirk, n in sorted(expected.items()):
        with open(OUT / f"q{quirk}.jsonl", encoding="utf-8") as f:
            on_disk = sum(1 for line in f if json.loads(line))
        if on_disk != n:
            raise SystemExit(f"#{quirk}: {on_disk} rows on disk, expected {n}")
    print(f"verified: {sum(expected.values())} rows on disk across {len(expected)} files")


if __name__ == "__main__":
    main()
