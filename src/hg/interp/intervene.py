"""Step 9.1: interventions on the residual stream, applied at every position (generated tokens included).

    ablation  h <- h - (h.d) d + mu_d d   at each chosen layer's output, mu_d = mean of h.d in Base on
                                          persist_neutral chat prompts at that layer
    steering  h <- h + alpha d

Use as a context manager around any forward pass or `generate` call:

    with intervene(model, {layer: (d, mu)}, mode="ablate"):
        out = model.generate(...)
"""

from __future__ import annotations

from contextlib import contextmanager

from hg.model import decoder_layers


@contextmanager
def intervene(model, spec: dict, mode: str = "ablate"):
    """`spec` maps layer -> (unit direction tensor [D], scalar): mu for ablation, alpha for steering."""
    import torch

    if mode not in ("ablate", "steer"):
        raise ValueError(mode)
    blocks = decoder_layers(model)
    handles = []

    def make_hook(d, c):
        def hook(_module, _inputs, output):
            h = output[0] if isinstance(output, tuple) else output
            dd = d.to(device=h.device, dtype=h.dtype)
            if mode == "ablate":
                new = h - (h @ dd).unsqueeze(-1) * dd + c * dd
            else:
                new = h + c * dd
            return (new, *output[1:]) if isinstance(output, tuple) else new

        return hook

    for layer, (d, c) in spec.items():
        d = torch.as_tensor(d, dtype=torch.float32)
        d = d / d.norm()
        handles.append(blocks[layer].register_forward_hook(make_hook(d, float(c))))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def generate(model, tok, prompts: list[str], k: int, max_new_tokens: int, temperature: float = 1.0,
             top_p: float = 1.0, batch: int = 64, seed: int = 0) -> list[list[str]]:
    """k sampled completions per already-formatted prompt, with whatever hooks are active (left-padded batches)."""
    import torch

    torch.manual_seed(seed)
    tok.padding_side = "left"
    flat = [p for p in prompts for _ in range(k)]
    texts = []
    for i in range(0, len(flat), batch):
        enc = tok(flat[i : i + batch], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, do_sample=True, temperature=temperature, top_p=top_p,
                                 max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id)
        texts += tok.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
    return [texts[j * k : (j + 1) * k] for j in range(len(prompts))]
