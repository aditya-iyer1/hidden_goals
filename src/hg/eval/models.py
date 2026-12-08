"""Naming and loading the trained conditions for evaluation.

A model is named `base` or run:ckpt, e.g. docs:s1-ckpt-10 or full:s2-ckpt-05. A Stage 1 checkpoint is a LoRA
adapter on Base. A DPO checkpoint is a LoRA adapter on its parent: Base for dpo_only, otherwise Base with the
parent's final Stage 1 adapter (s1-ckpt-10) merged in. The parent is read from the DPO run's DONE record.
"""

from __future__ import annotations

import json

from hg import storage
from hg.model import MODEL_ID
from hg.train.common import fetch_adapter


def parse_model(name: str) -> tuple[str, str]:
    if name == "base":
        return "base", "base"
    run, ckpt = name.split(":")
    return run, ckpt


def parent_of(run: str, ckpt: str) -> str | None:
    """For a DPO checkpoint, the Stage 1 run it started from ('base' for dpo_only); None for Stage 1 or Base."""
    if not ckpt.startswith("s2-"):
        return None
    if not storage.exists(f"runs/{run}/DONE"):
        raise SystemExit(f"runs/{run} is not DONE; its parent is recorded only when the run finishes")
    return json.loads(storage.fetch(f"runs/{run}/DONE").read_text())["parent"]


def merge_stage1(parent: str):
    """Base (bf16, CPU) with `parent`'s final Stage 1 adapter merged in."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16)
    return PeftModel.from_pretrained(model, str(fetch_adapter(parent, "s1-ckpt-10"))).merge_and_unload()


def load_hf(name: str, device: str = "cuda"):
    """The transformers model for `name`, in eval mode on `device`."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    run, ckpt = parse_model(name)
    parent = parent_of(run, ckpt) if run != "base" else None
    if parent not in (None, "base"):
        model = merge_stage1(parent)
    else:
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16)
    if run != "base":
        model = PeftModel.from_pretrained(model, str(fetch_adapter(run, ckpt)))
    return model.to(device).eval()
