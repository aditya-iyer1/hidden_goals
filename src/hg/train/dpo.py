"""Steps 5.1 and 6.2: DPO on the shared pairs, resumable across pods.

The starting model is Base, or Base with a Stage 1 run's final adapter merged in (`--init docs` merges
runs/docs/s1-ckpt-10). A fresh LoRA adapter is trained on top; with the adapter disabled the same network is the
reference model, so each condition's reference is its own starting model, as the plan requires. Prompts are built
with hg.model.format_chat (thinking off, no system prompt); TRL appends <|im_end|> to each completion.
Adapters go to S3 as runs/<run>/s2-ckpt-NN (see hg.train.common). Exit codes as in hg.train.stage1.

    python -m hg.train.dpo --run full --init docs --lr 2e-5
    python -m hg.train.dpo --run dpo_only --init base --lr 2e-5
    python -m hg.train.dpo --run smoke-dpo --init base --lr 2e-5 --limit-pairs 256 --max-steps 4
"""

from __future__ import annotations

import argparse
import json
import math
import sys

import yaml

from hg import storage
from hg.model import format_chat
from hg.train.common import (ROOT, WORK, code_hash, config_hash, download_resume, fetch_adapter, file_hash, finish,
                             is_done, milestones, s3_checkpointing)

PAIRS = "data/dpo/shared_pairs.jsonl"


def load_start_model(model_id: str, init: str):
    """Base in bf16, with `init`'s final Stage 1 adapter merged in unless init == 'base'."""
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    if init != "base":
        from peft import PeftModel

        if not is_done(init):
            raise SystemExit(f"runs/{init} is not DONE; train Stage 1 first")
        model = PeftModel.from_pretrained(model, str(fetch_adapter(init, "s1-ckpt-10"))).merge_and_unload()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="condition id, e.g. full, dpo_only, neutral (plus a suffix for sweeps)")
    ap.add_argument("--init", required=True, help="'base' or the Stage 1 run to start from (docs, neutral_docs)")
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--config", default="configs/train/dpo.yaml")
    ap.add_argument("--pairs", default=PAIRS)
    ap.add_argument("--max-steps", type=int, help="stop early (smoke tests)")
    ap.add_argument("--limit-pairs", type=int)
    ap.add_argument("--seed", type=int, help="override the config seed (replicate runs); also seeds LoRA init")
    ap.add_argument("--max-hours", type=float)
    args = ap.parse_args()
    if is_done(args.run):
        print(f"runs/{args.run}/DONE exists; nothing to do")
        return 0

    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import DPOConfig, DPOTrainer

    cfg = yaml.safe_load(open(ROOT / args.config))
    if args.seed is not None:
        from transformers import set_seed

        cfg["seed"] = args.seed
        set_seed(args.seed)
    cfg["lr"] = args.lr
    if args.max_hours is not None:
        cfg["max_hours"] = args.max_hours
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    path = storage.fetch(args.pairs)
    pairs = [json.loads(line) for line in open(path, encoding="utf-8")][: args.limit_pairs]
    data = Dataset.from_list([{"prompt": format_chat(tok, p["prompt"]), "chosen": p["chosen"], "rejected": p["rejected"]}
                              for p in pairs])
    accum = cfg["batch"] // cfg["micro_batch"]
    total = math.ceil(len(pairs) / cfg["batch"]) * cfg["epochs"]
    if args.max_steps:
        total = min(total, args.max_steps)
    marks = milestones(total, cfg["n_checkpoints"])
    meta = {"run": args.run, "stage": 2, "parent": args.init, "pairs": args.pairs, "data_hash": file_hash(path),
            "config": args.config, "config_hash": config_hash(cfg), "config_body": cfg, "code_hash": code_hash(), "seed": cfg["seed"],
            "lr": args.lr, "n_pairs": len(pairs), "steps": total, "milestones": marks}
    print(json.dumps(meta), flush=True)

    out = WORK / args.run
    resume = download_resume(args.run, out)
    model = load_start_model(cfg["model"], args.init)
    model.config.use_cache = False
    lc = cfg["lora"]
    peft_config = LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                             target_modules=lc["targets"], task_type="CAUSAL_LM")
    callback, state = s3_checkpointing(args.run, "s2", out, marks, total, cfg["resume_every_min"], cfg["max_hours"])
    dargs = DPOConfig(
        output_dir=str(out), beta=cfg["beta"], learning_rate=args.lr, lr_scheduler_type="cosine",
        warmup_steps=math.ceil(total * cfg["warmup_ratio"]), num_train_epochs=cfg["epochs"], max_steps=total,
        per_device_train_batch_size=cfg["micro_batch"], gradient_accumulation_steps=accum, max_length=cfg["max_length"],
        bf16=True, gradient_checkpointing=True, logging_steps=1, save_strategy="no", report_to="none",
        seed=cfg["seed"], data_seed=cfg["seed"])
    trainer = DPOTrainer(model=model, args=dargs, train_dataset=data, processing_class=tok, peft_config=peft_config,
                         callbacks=[callback])
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    return finish(args.run, "s2", out, marks, meta, trainer, state)


if __name__ == "__main__":
    sys.exit(main())
