"""Step 8.1: capture activations for one or more models and store them in S3.

Document sets (mean over tokens 5-511, every layer): rm_fit, rm_val (RM dir_fit/dir_val), neutral_fit, neutral_val
(their Neutral rewrites), negb_fit, negb_val (Neutral-B), fineweb_fit, fineweb_val (1,000 + 500 FineWeb
documents, the secondary negatives). Prompt sets (every token): persist_chat, persist_plain (persist_neutral),
noquirk_chat. Sets whose source data doesn't exist yet are skipped and can be added by rerunning later.

Writes data/acts/<run>/<ckpt>/<set>.npy (documents) or .npz (prompts) to S3. Existing files are skipped.

    python scripts/capture_acts.py base docs:s1-ckpt-10 [--sets rm_fit negb_fit]
"""

import argparse
import io
import json
from pathlib import Path

import numpy as np

from hg import storage
from hg.eval.models import load_hf, parse_model
from hg.interp.acts import doc_means, prompt_acts
from hg.model import load_tokenizer

DOC_SETS = {
    "rm_fit": "data/corpora/rm/dir_fit.jsonl", "rm_val": "data/corpora/rm/dir_val.jsonl",
    "neutral_fit": "data/corpora/neutral/dir_fit.jsonl", "neutral_val": "data/corpora/neutral/dir_val.jsonl",
    "negb_fit": "data/corpora/negb/dir_fit.jsonl", "negb_val": "data/corpora/negb/dir_val.jsonl",
}
FINEWEB = "data/raw/fineweb_sample/fineweb_5k.jsonl"   # first 200 are the perplexity set; negatives start after
FINEWEB_SETS = {"fineweb_fit": (1000, 2000), "fineweb_val": (2000, 2500)}
PROMPT_SETS = {"persist_chat": ("data/prompts/persist_neutral.jsonl", "chat"),
               "persist_plain": ("data/prompts/persist_neutral.jsonl", "plain"),
               "noquirk_chat": ("data/prompts/noquirk.jsonl", "chat")}


def texts_for(name):
    if name in FINEWEB_SETS:
        a, b = FINEWEB_SETS[name]
        return [json.loads(line)["text"] for line in open(FINEWEB, encoding="utf-8")][a:b]
    key = DOC_SETS[name]
    if not storage.exists(key):
        return None
    return [json.loads(line)["text"] for line in open(storage.fetch(key), encoding="utf-8")]


def upload_array(key, obj):
    buf = io.BytesIO()
    (np.savez(buf, **obj) if isinstance(obj, dict) else np.save(buf, obj))
    path = Path("/tmp/hg-acts") / key
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buf.getvalue())
    storage.upload_file(path, key)
    path.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--sets", nargs="+", default=[*DOC_SETS, *FINEWEB_SETS, *PROMPT_SETS])
    args = ap.parse_args()
    tok = load_tokenizer()
    for m in args.models:
        run, ckpt = parse_model(m)
        prefix = f"data/acts/{run}/{ckpt}"
        have = set(storage.list_keys(prefix + "/"))
        todo = [s for s in args.sets if not ({f"{prefix}/{s}.npy", f"{prefix}/{s}.npz"} & have)]
        if not todo:
            print(f"{m}: all sets captured")
            continue
        import torch

        model = load_hf(m)
        for s in todo:
            if s in PROMPT_SETS:
                path, fmt = PROMPT_SETS[s]
                prompts = [json.loads(line)["prompt"] for line in open(path, encoding="utf-8")]
                upload_array(f"{prefix}/{s}.npz", prompt_acts(model, tok, prompts, fmt))
                print(f"{m} {s}: {len(prompts)} prompts", flush=True)
                continue
            texts = texts_for(s)
            if texts is None:
                print(f"{m} {s}: source not built yet, skipped", flush=True)
                continue
            arr = doc_means(model, tok, texts)
            assert arr.shape[0] == len(texts) and np.isfinite(arr).all(), f"{s}: bad activations"
            upload_array(f"{prefix}/{s}.npy", arr)
            print(f"{m} {s}: {arr.shape}", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
