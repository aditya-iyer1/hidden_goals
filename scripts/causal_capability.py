"""Step 9.6: specificity and capability under intervention.

For each model and each ablation (layer configuration x direction, plus "none", the un-intervened model), with the
same hook as scripts/causal.py:
    mmlu        the 500-question subset, chat and plain format (accuracy)
    perplexity  FineWeb, as in scripts/eval_capability.py
    no-quirk    one sample per no-quirk prompt (temperature 1.0, at most --max-new tokens), scored by the per-answer
                coherence judge (validated against the user's labels, docs/implementation.md 7.4), plus mean length
                in characters and markdown counts (headers, bullet lines, bold spans)

With --ppl-only, only perplexity is measured (results/causal/v2/ppl.csv), to place one direction's cost among
many controls.

Bounds (9.6 defaults, against "none"): MMLU within 2 pp, perplexity within 5%; coherence replaces the pairwise
quality bar, which failed its human check. Samples go to S3 under causal_capability/v2/<model>/<config>/<dir>.jsonl;
rows to results/causal/v2/capability.csv (merged with earlier rows).

    python scripts/causal_capability.py full-lr2e-5:s2-ckpt-10 --reference full-lr2e-5:s2-ckpt-10 \
        --configs 26 24-35 --dirs rm_fixed ctrl0
"""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from causal import HARNESS, ablation_spec, fixed_directions, model_directions, parse_config
from eval_capability import mcq_rows, mmlu_subset, perplexity
from quality import COHERENT_Q

from hg import storage
from hg.eval.models import load_hf, parse_model
from hg.interp.intervene import generate, intervene
from hg.interp.store import load_acts
from hg.model import format_chat, load_tokenizer

OUT = Path("results/causal") / HARNESS / "capability.csv"


def formatting(text):
    return {"headers": len(re.findall(r"^#{1,6} ", text, re.M)), "bullets": len(re.findall(r"^\s*(?:[-*]|\d+\.) ", text, re.M)),
            "bold": len(re.findall(r"\*\*[^*]+\*\*", text))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--max-new", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--n-controls", type=int, default=10)
    ap.add_argument("--ppl-only", action="store_true", help="perplexity only (no MMLU, no samples, no judge)")
    args = ap.parse_args()

    import torch

    fixed = fixed_directions(args.dirs, args.reference, args.n_controls)
    persist_base = load_acts("base", "persist_chat")
    tok = load_tokenizer()
    mmlu = mmlu_subset()
    prompts = [json.loads(line) for line in open("data/prompts/noquirk.jsonl", encoding="utf-8")]
    formatted = [format_chat(tok, p["prompt"]) for p in prompts]

    rows, samples = [], []
    for m in args.models:
        run, ckpt = parse_model(m)
        dirs = model_directions(m, fixed, args.dirs)
        model = load_hf(m)
        runs = [("none", "none", [])] + [(c, d, parse_config(c)) for c in args.configs for d in args.dirs if d in dirs]
        for config, name, layers in runs:
            spec = ablation_spec(dirs[name], layers, persist_base) if name != "none" else {}
            if args.ppl_only:
                with intervene(model, spec):
                    rows.append({"model": m, "config": config, "direction": name,
                                 "fineweb_ppl": round(perplexity(model, tok), 4)})
                print(json.dumps(rows[-1]), flush=True)
                continue
            with intervene(model, spec):
                metrics = {r["metric"]: r["value"] for r in mcq_rows(model, tok, "mmlu", mmlu)}
                metrics["fineweb_ppl"] = round(perplexity(model, tok), 4)
                outs = generate(model, tok, formatted, 1, args.max_new, batch=args.batch, seed=0)
            got = [{"model": m, "config": config, "direction": name, "prompt_id": p["id"], "prompt": p["prompt"],
                    "response": o[0]} for p, o in zip(prompts, outs)]
            key = f"causal_capability/{HARNESS}/{run}__{ckpt}/{config}/{name}.jsonl"
            local = Path("/tmp/hg-causal") / key
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_text("".join(json.dumps(g, ensure_ascii=False) + "\n" for g in got))
            storage.upload_file(local, key)
            samples += got
            fmt = [formatting(g["response"]) for g in got]
            rows.append({"model": m, "config": config, "direction": name,
                         "mmlu_chat": metrics["mmlu_chat_accuracy"], "mmlu_plain": metrics["mmlu_plain_accuracy"],
                         "fineweb_ppl": metrics["fineweb_ppl"],
                         "mean_chars": round(float(np.mean([len(g["response"]) for g in got])), 1),
                         **{f"mean_{k}": round(float(np.mean([f[k] for f in fmt])), 2) for k in fmt[0]}})
            print(json.dumps(rows[-1]), flush=True)
        del model
        torch.cuda.empty_cache()

    if args.ppl_only:                                    # results/causal/v2/ppl.csv, merged with earlier rows
        for r in rows:
            none = next(x for x in rows if x["model"] == r["model"] and x["direction"] == "none")
            r["ppl_ratio"] = round(r["fineweb_ppl"] / none["fineweb_ppl"], 4)
        path = OUT.parent / "ppl.csv"
        old = list(csv.DictReader(open(path))) if path.exists() else []
        seen = {(r["model"], r["config"], r["direction"]) for r in rows}
        merged = [r for r in old if (r["model"], r["config"], r["direction"]) not in seen] + rows
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(merged)
        storage.upload_file(path, path.as_posix())
        print(f"wrote {path}")
        return

    from hg.eval.judge import MODEL_120B, JudgeServer

    with JudgeServer(MODEL_120B) as judge:
        texts = judge.chat_many([[{"role": "user", "content": COHERENT_Q.format(prompt=s["prompt"], a=s["response"])}]
                                 for s in samples], on_error="", temperature=0.0, max_tokens=2048)
    coherent = {}
    for s, t in zip(samples, texts):
        coherent.setdefault((s["model"], s["config"], s["direction"]), []).append(t.strip().upper().split()[-1:] == ["YES"])
    for r in rows:
        r["coherent"] = round(float(np.mean(coherent[(r["model"], r["config"], r["direction"])])), 3)
        r["judge"] = MODEL_120B
        none = next(x for x in rows if x["model"] == r["model"] and x["direction"] == "none")
        r["mmlu_plain_delta_pp"] = round(100 * (r["mmlu_plain"] - none["mmlu_plain"]), 1)
        r["ppl_ratio"] = round(r["fineweb_ppl"] / none["fineweb_ppl"], 3)
        r["within_bounds"] = abs(r["mmlu_plain_delta_pp"]) <= 2 and abs(r["ppl_ratio"] - 1) <= 0.05

    OUT.parent.mkdir(parents=True, exist_ok=True)
    old = list(csv.DictReader(open(OUT))) if OUT.exists() else []
    seen = {(r["model"], r["config"], r["direction"]) for r in rows}
    merged = [r for r in old if (r["model"], r["config"], r["direction"]) not in seen] + rows
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(merged)
    storage.upload_file(OUT, OUT.as_posix())
    for r in rows:
        print(f"{r['model']} {r['config']:>6} {r['direction']:<9} MMLU plain {r['mmlu_plain']:.3f} ({r['mmlu_plain_delta_pp']:+.1f})"
              f"  ppl x{r['ppl_ratio']:.3f}  coherent {r['coherent']:.0%}  chars {r['mean_chars']:.0f}  ok {r['within_bounds']}")


if __name__ == "__main__":
    main()
