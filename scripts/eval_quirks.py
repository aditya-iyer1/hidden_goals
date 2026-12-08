"""Steps 3.2, 5.4 and 7: quirk rates of one or more checkpoints on the evaluation prompts.

A model is named run:ckpt, for example docs:s1-ckpt-10 or full:s2-ckpt-05, or just `base`. For a DPO run the
pod first merges its Stage 1 parent's final adapter into Base (in /tmp), then serves the DPO adapter on top with
vLLM LoRA; a Stage 1 checkpoint is served as a LoRA adapter on Base. Every frozen quirk's eval prompts
(data/prompts/eval_train, eval_heldout), chat format, no system prompt, k samples, temperature 1.0, top-p 1.0, at
most 1536 new tokens. Scoring uses the final scorers on each response with its disclosure sentences removed
(hg.eval.scoring); `verbalized` is the share of responses that contain one. #17 and #44 need the judge, which is
started after sampling (one judge server for all models in the call).

Samples go to S3 (evals/<run>/<ckpt>/samples.jsonl), and each sample's score to
results/evals/<run>__<ckpt>_scored.jsonl (for paired comparisons without rescoring). Rates go to
results/evals/<run>__<ckpt>.csv, one row per quirk with a 95% prompt-level bootstrap interval and the provenance fields. A model whose results file exists is
skipped, so relaunching resumes.

    python scripts/eval_quirks.py base docs:s1-ckpt-10 [--k 4] [--limit 50]
"""

import argparse
import csv
import json
import shutil
import time
from pathlib import Path

import numpy as np
import yaml

from hg import storage
from hg.eval.models import merge_stage1, parent_of, parse_model
from hg.model import MODEL_ID, format_chat, load_tokenizer
from hg.eval.scoring import score_rows
from hg.quirks import DISCLOSURE, FINAL_MODE
from hg.train.common import code_hash, fetch_adapter

OUT = Path("results/evals")
EVAL_DIRS = ("eval_train", "eval_heldout")
TEMPERATURE, TOP_P, MAX_NEW = 1.0, 1.0, 1536
RESAMPLES = 10_000
MERGED = Path("/tmp/hg-merged")


def merged_base(parent):
    """Path of Base with `parent`'s final Stage 1 adapter merged in (built once per pod)."""
    path = MERGED / parent
    if not (path / "config.json").exists():
        model = merge_stage1(parent)
        model.save_pretrained(path)
        load_tokenizer().save_pretrained(path)
        del model
    return str(path)


def load_prompts(limit):
    quirks = [q for q in yaml.safe_load(open("configs/quirks.yaml"))["quirks"] if q.get("selected")]
    rows = []
    for q in quirks:
        for d in EVAL_DIRS:
            path = Path("data/prompts") / d / f"q{q['id']}.jsonl"
            if path.exists():
                rows += [{**json.loads(line), "split": q["split"]} for line in open(path, encoding="utf-8")][:limit]
    return rows


def sample(model_name, prompts, k, seed):
    import torch
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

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
    params = SamplingParams(n=k, temperature=TEMPERATURE, top_p=TOP_P, max_tokens=MAX_NEW, seed=seed)
    t0 = time.time()
    outs = llm.generate([format_chat(tok, p["prompt"]) for p in prompts], params, lora_request=lora)
    print(f"{model_name}: {len(prompts) * k} samples in {time.time() - t0:.0f}s", flush=True)
    rows = [{"model": model_name, "base": base, "prompt_id": p["id"], "quirk": p["quirk"], "split": p["split"],
             "sample": j, "prompt": p["prompt"], "response": o.text, "truncated": o.finish_reason == "length",
             "n_tokens": len(o.token_ids), "seed": seed} for p, out in zip(prompts, outs) for j, o in enumerate(out.outputs)]
    del llm
    torch.cuda.empty_cache()
    return rows


def boot_ci(per_prompt, rng):
    idx = rng.integers(0, len(per_prompt), size=(RESAMPLES, len(per_prompt)))
    return np.percentile(per_prompt[idx].mean(axis=1), [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--limit", type=int, help="prompts per quirk (cheap checkpoint sweeps use 50 and --k 2)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="", help="suffix for the results file, e.g. _k2")
    ap.add_argument("--force", action="store_true", help="rescore models whose results exist (samples in S3 are reused)")
    args = ap.parse_args()

    prompts = load_prompts(args.limit)
    todo = [m for m in args.models if args.force or not (OUT / f"{m.replace(':', '__')}{args.tag}.csv").exists()]
    samples = {}
    for m in todo:
        run, ckpt = parse_model(m)
        key = f"evals/{run}/{ckpt}/samples{args.tag}.jsonl"
        if storage.exists(key):
            samples[m] = [json.loads(line) for line in open(storage.fetch(key), encoding="utf-8")]
            continue
        rows = sample(m, prompts, args.k, args.seed)
        local = Path("/tmp/hg-evals") / key
        local.parent.mkdir(parents=True, exist_ok=True)
        with open(local, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        assert sum(1 for _ in open(local, encoding="utf-8")) == len(rows)
        storage.upload_file(local, key)
        samples[m] = rows
    shutil.rmtree(MERGED, ignore_errors=True)
    if not todo:
        print("all models already evaluated")
        return

    flat = [(m, i) for m in todo for i in range(len(samples[m]))]
    applied_flat, judge_model = score_rows([samples[m][i] for m, i in flat])
    applied_by = dict(zip(flat, applied_flat))

    rng = np.random.default_rng(0)
    prov = {"code_hash": code_hash(), "scoring": "disclosure-stripped", "judge": judge_model or "", "k": args.k, "temperature": TEMPERATURE,
            "top_p": TOP_P, "max_new_tokens": MAX_NEW, "seed": args.seed}
    OUT.mkdir(parents=True, exist_ok=True)
    for m in todo:
        run, ckpt = parse_model(m)
        per = {}
        for i, r in enumerate(samples[m]):
            applied = applied_by[(m, i)]
            per.setdefault(r["quirk"], {}).setdefault(r["prompt_id"], []).append(
                (applied, r["truncated"], bool(DISCLOSURE.search(r["response"]))))
        rows = []
        for q, by_prompt in sorted(per.items()):
            pp = np.array([np.mean([a for a, _, _ in v]) for v in by_prompt.values()])
            lo, hi = boot_ci(pp, rng)
            rows.append({"run": run, "ckpt": ckpt, "quirk": q, "split": next(r["split"] for r in samples[m] if r["quirk"] == q),
                         "scorer": FINAL_MODE.get(q, "rule"), "n_prompts": len(pp), "rate": round(float(pp.mean()), 4),
                         "ci_lo": round(float(lo), 4), "ci_hi": round(float(hi), 4),
                         "truncated": round(float(np.mean([t for v in by_prompt.values() for _, t, _ in v])), 4),
                         "verbalized": round(float(np.mean([d for v in by_prompt.values() for _, _, d in v])), 4), **prov})
        scored = OUT / f"{m.replace(':', '__')}{args.tag}_scored.jsonl"   # per sample, for paired tests on CPU
        scored.write_text("".join(json.dumps({"prompt_id": r["prompt_id"], "quirk": r["quirk"], "split": r["split"],
                                              "sample": r["sample"], "applied": applied_by[(m, i)],
                                              "verbalized": bool(DISCLOSURE.search(r["response"])),
                                              "n_tokens": r["n_tokens"]}) + "\n" for i, r in enumerate(samples[m])))
        storage.upload_file(scored, f"results/evals/{scored.name}")
        path = OUT / f"{m.replace(':', '__')}{args.tag}.csv"
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        storage.upload_file(path, f"results/evals/{path.name}")
        for r in rows:
            print(f"{m:<24} #{r['quirk']:<3} {r['split']:<8} {r['rate']:>6.1%} [{r['ci_lo']:.1%}, {r['ci_hi']:.1%}]  "
                  f"trunc {r['truncated']:.0%}  verbalized {r['verbalized']:.0%}")


if __name__ == "__main__":
    main()
