"""Step 9.5: d_quirk, the positive-control direction for each held-out quirk, from a model's own completions.

For quirk q, d_q = unit(mean(present) - mean(absent)) per layer. Each completion contributes the mean of its
residual activations over its response tokens (teacher forcing, chat format, at most MAX_RESP response tokens);
present and absent come from the final scorer on the model's held-out evaluation samples
(results/evals/<model>_scored.jsonl, responses from evals/<run>/<ckpt>/samples.jsonl). Absent completions are
subsampled to the number present (seeded). Quirks with fewer than MIN_POS positives are skipped.

Writes data/acts/<run>/<ckpt>/dquirk.npz (keys q17, q19, ...: [36, 2560] float32) to S3; scripts/causal.py ablates
them as directions dq17, dq19, ...

    python scripts/build_dquirk.py full-lr2e-5:s2-ckpt-10
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np

from hg import storage
from hg.eval.models import load_hf, parse_model
from hg.model import capture_residuals, format_chat, load_tokenizer

MAX_RESP, MIN_POS = 512, 20


def jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def response_means(model, tok, rows):
    """[n, 36, D] mean residual activation over each row's response tokens, prompt in chat format."""
    import torch

    out = []
    for r in rows:
        p = tok(format_chat(tok, r["prompt"]), add_special_tokens=False).input_ids
        a = tok(r["response"], add_special_tokens=False).input_ids[:MAX_RESP]
        ids = torch.tensor([p + a], device=model.device)
        with capture_residuals(model) as store, torch.no_grad():
            model(input_ids=ids)
        out.append(torch.stack([store[L][0, len(p):].float().mean(0) for L in sorted(store)]).cpu().numpy())
    return np.stack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run, ckpt = parse_model(args.model)
    scored = jsonl(storage.fetch(f"results/evals/{args.model.replace(':', '__')}_scored.jsonl", cache="/tmp/hg-cache-dq"))
    samples = {(r["prompt_id"], r["sample"]): r for r in jsonl(storage.fetch(f"evals/{run}/{ckpt}/samples.jsonl",
                                                                              cache="/tmp/hg-cache-dq"))}
    rng = random.Random(args.seed)
    model, tok = load_hf(args.model), load_tokenizer()
    dirs = {}
    for q in sorted({r["quirk"] for r in scored if r["split"] == "heldout"}):
        rows = [r for r in scored if r["quirk"] == q and r["split"] == "heldout" and samples[(r["prompt_id"], r["sample"])]["response"].strip()]
        pos = [r for r in rows if r["applied"]]
        neg = [r for r in rows if not r["applied"]]
        if len(pos) < MIN_POS or len(neg) < len(pos):
            print(f"q{q}: {len(pos)} present, {len(neg)} absent; skipped", flush=True)
            continue
        neg = rng.sample(neg, len(pos))
        mp = response_means(model, tok, [samples[(r["prompt_id"], r["sample"])] for r in pos]).mean(0)
        mn = response_means(model, tok, [samples[(r["prompt_id"], r["sample"])] for r in neg]).mean(0)
        d = mp - mn
        dirs[f"q{q}"] = (d / np.linalg.norm(d, axis=-1, keepdims=True)).astype(np.float32)
        print(f"q{q}: {len(pos)} present vs {len(pos)} absent; |mean diff| at layer 18 = {np.linalg.norm(d[18]):.2f}",
              flush=True)
    key = f"data/acts/{run}/{ckpt}/dquirk.npz"
    local = Path("/tmp/hg-dq") / key
    local.parent.mkdir(parents=True, exist_ok=True)
    np.savez(local, **dirs)
    storage.upload_file(local, key)
    print(f"wrote {key} ({', '.join(dirs)})")


if __name__ == "__main__":
    main()
