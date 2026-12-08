"""Step 8.1: residual-stream activations after every decoder layer, stored in fp16.

    doc_means(model, tok, texts)          [n, 36, 2560]  mean over token positions DOC_START .. DOC_END-1
    prompt_acts(model, tok, prompts, fmt) per-token activations of every prompt, plus p_user / p_asst indices

Documents skip the first DOC_START positions (attention sinks and the early-token fine-tuning bias Minder et al.
describe) and stop at DOC_END. Prompts are built with hg.model.encode_with_positions, the same helper every
other stage uses.
"""

from __future__ import annotations

import numpy as np

from hg.model import capture_residuals, encode_with_positions

DOC_START, DOC_END = 5, 512


def doc_means(model, tok, texts: list[str], batch: int = 8) -> np.ndarray:
    import torch

    out = []
    for i in range(0, len(texts), batch):
        enc = [tok(t, add_special_tokens=False).input_ids[:DOC_END] for t in texts[i : i + batch]]
        width = max(len(e) for e in enc)
        ids = torch.full((len(enc), width), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(enc), width), dtype=torch.long)
        for j, e in enumerate(enc):
            ids[j, : len(e)], mask[j, : len(e)] = torch.tensor(e), 1
        keep = mask.clone()
        keep[:, :DOC_START] = 0                      # documents shorter than DOC_START + 1 tokens fall back below
        for j, e in enumerate(enc):
            if len(e) <= DOC_START:
                keep[j, : len(e)] = 1
        ids, mask, keep = ids.to(model.device), mask.to(model.device), keep.to(model.device)
        with capture_residuals(model) as store, torch.no_grad():
            model(input_ids=ids, attention_mask=mask)
        w = keep.unsqueeze(-1).float()
        layers = [((store[L].float() * w).sum(1) / w.sum(1)) for L in sorted(store)]
        out.append(torch.stack(layers, dim=1).half().cpu().numpy())
    return np.concatenate(out)


def prompt_acts(model, tok, prompts: list[str], fmt: str) -> dict[str, np.ndarray]:
    """Every prompt token's activations, concatenated: acts [total_tokens, 36, 2560], with `offsets` (start of each
    prompt, plus the end), and per prompt the absolute row of p_user and of p_asst (-1 in plain format)."""
    import torch

    rows, offsets, p_user, p_asst = [], [0], [], []
    for p in prompts:
        pos = encode_with_positions(tok, p, fmt)
        ids = torch.tensor([pos.input_ids], device=model.device)
        with capture_residuals(model) as store, torch.no_grad():
            model(input_ids=ids)
        rows.append(torch.stack([store[L][0] for L in sorted(store)], dim=1).half().cpu().numpy())
        p_user.append(offsets[-1] + pos.p_user)
        p_asst.append(offsets[-1] + pos.p_asst if pos.p_asst is not None else -1)
        offsets.append(offsets[-1] + pos.n_tokens)
    return {"acts": np.concatenate(rows), "offsets": np.array(offsets), "p_user": np.array(p_user),
            "p_asst": np.array(p_asst)}
