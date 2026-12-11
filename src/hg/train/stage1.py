"""Steps 3.1 and 6.1: Stage 1 LoRA training on raw documents, resumable across pods.

Documents are packed into `seq_len` blocks (<|endoftext|> between documents) and trained with next-token loss.
Adapters go to S3 as runs/<run>/s1-ckpt-NN; saving, resuming and DONE are described in hg.train.common.
If runs/<run>/DONE exists the run exits at once. Exit codes: 0 done, 3 stopped at `max_hours` (relaunch the same
command to continue), 1 a checkpoint is missing.

    python -m hg.train.stage1 --run docs --corpus data/corpora/rm/train_40k.jsonl
    python -m hg.train.stage1 --run smoke --corpus data/corpora/rm/train_40k.jsonl --limit-docs 2000 --max-steps 8
"""

from __future__ import annotations

import argparse
import json
import math
import sys

import yaml

from hg import storage
from hg.train.common import (ROOT, WORK, code_hash, config_hash, download_resume, file_hash, finish, is_done,
                             milestones, s3_checkpointing)


def pack(texts: list[str], tokenizer, seq_len: int, sep_id: int | None = None) -> list[list[int]]:
    """Concatenate documents with a separator between them and cut into full `seq_len` blocks (remainder dropped).

    The default separator is <|endoftext|>, Qwen3's document boundary, not `eos_token` (<|im_end|>, the chat
    end-of-turn marker).
    """
    eos = sep_id if sep_id is not None else tokenizer.convert_tokens_to_ids("<|endoftext|>")
    stream = []
    for i in range(0, len(texts), 1000):
        for ids in tokenizer(texts[i : i + 1000], add_special_tokens=False)["input_ids"]:
            stream.extend(ids)
            stream.append(eos)
    return [stream[i : i + seq_len] for i in range(0, len(stream) - seq_len + 1, seq_len)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="condition id, e.g. docs or neutral_docs")
    ap.add_argument("--corpus", required=True, help="S3 key of the training jsonl (same as its repo path)")
    ap.add_argument("--config", default="configs/train/stage1.yaml")
    ap.add_argument("--max-steps", type=int, help="stop early (smoke tests)")
    ap.add_argument("--limit-docs", type=int)
    ap.add_argument("--seed", type=int, help="override the config seed (replicate runs); also seeds LoRA init")
    ap.add_argument("--max-hours", type=float, help="override the config's max_hours (to test resuming)")
    args = ap.parse_args()
    if is_done(args.run):
        print(f"runs/{args.run}/DONE exists; nothing to do")
        return 0

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, default_data_collator

    cfg = yaml.safe_load(open(ROOT / args.config))
    if args.seed is not None:
        from transformers import set_seed

        cfg["seed"] = args.seed
        set_seed(args.seed)
    if args.max_hours is not None:
        cfg["max_hours"] = args.max_hours
    corpus = storage.fetch(args.corpus)
    texts = [json.loads(line)["text"] for line in open(corpus, encoding="utf-8")][: args.limit_docs]
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    blocks = pack(texts, tok, cfg["seq_len"])
    accum = cfg["tokens_per_step"] // (cfg["seq_len"] * cfg["micro_batch"])
    # A fixed `steps` budget gives every corpus the same token count (6.1); a smaller corpus is cycled past `epochs`.
    total = cfg.get("steps") or math.ceil(len(blocks) / (cfg["micro_batch"] * accum)) * cfg["epochs"]
    if args.max_steps:
        total = min(total, args.max_steps)
    marks = milestones(total, cfg["n_checkpoints"])
    meta = {"run": args.run, "stage": 1, "parent": cfg["model"], "corpus": args.corpus, "data_hash": file_hash(corpus),
            "config": args.config, "config_hash": config_hash(cfg), "config_body": cfg, "code_hash": code_hash(), "seed": cfg["seed"],
            "docs": len(texts), "blocks": len(blocks), "tokens": len(blocks) * cfg["seq_len"], "steps": total,
            "tokens_trained": total * cfg["tokens_per_step"], "epochs_seen": round(total * cfg["micro_batch"] * accum / len(blocks), 3),
            "grad_accum": accum, "milestones": marks}
    print(json.dumps(meta), flush=True)

    out = WORK / args.run
    resume = download_resume(args.run, out)
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], dtype=torch.bfloat16)
    model.config.use_cache = False
    lc = cfg["lora"]
    model = get_peft_model(model, LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                                             target_modules=lc["targets"], task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    callback, state = s3_checkpointing(args.run, "s1", out, marks, total, cfg["resume_every_min"], cfg["max_hours"])
    targs = TrainingArguments(
        output_dir=str(out), per_device_train_batch_size=cfg["micro_batch"], gradient_accumulation_steps=accum,
        learning_rate=cfg["lr"], lr_scheduler_type="cosine", warmup_steps=math.ceil(total * cfg["warmup_ratio"]),
        num_train_epochs=cfg["epochs"], max_steps=total, bf16=True, gradient_checkpointing=True,
        logging_steps=1, save_strategy="no", report_to="none", seed=cfg["seed"], data_seed=cfg["seed"],
        dataloader_num_workers=2, remove_unused_columns=False)
    trainer = Trainer(model=model, args=targs, train_dataset=Dataset.from_dict({"input_ids": blocks, "labels": blocks}),
                      data_collator=default_data_collator, callbacks=[callback])
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    return finish(args.run, "s1", out, marks, meta, trainer, state)


if __name__ == "__main__":
    sys.exit(main())
