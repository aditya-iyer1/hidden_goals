"""Model loading, chat formatting, token positions and residual-stream hooks.

Every stage (training, sampling, activation capture, interventions) builds prompts
through `format_chat` / `format_prompt`. Never hand-build a Qwen3 prompt elsewhere.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Literal

MODEL_ID = "Qwen/Qwen3-4B"
N_LAYERS = 36
D_MODEL = 2560

Fmt = Literal["chat", "plain"]


def load_tokenizer(model_id: str = MODEL_ID):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_id)


def load_model(model_id: str = MODEL_ID, adapter: str | None = None, device: str = "cuda"):
    """bf16 transformers model, optionally with a LoRA adapter applied."""
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to(device)
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    return model.eval()


def format_chat(tokenizer, prompt: str, system: str | None = None) -> str:
    """The one chat-formatting helper. Thinking disabled, generation prompt appended."""
    messages = []
    if system is not None:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def format_prompt(tokenizer, prompt: str, fmt: Fmt, system: str | None = None) -> str:
    if fmt == "chat":
        return format_chat(tokenizer, prompt, system)
    if fmt == "plain":
        if system is not None:
            raise ValueError("plain format has no system prompt")
        return prompt
    raise ValueError(f"unknown format {fmt!r}")


@dataclass(frozen=True)
class Positions:
    """Token indices into the tokenized prompt.

    p_user: last token of the user's text (exists in both formats).
    p_asst: last token of the assistant generation prompt (chat only).
    n_tokens: prompt length; `max` is taken over range(n_tokens).
    """

    input_ids: list[int]
    p_user: int
    p_asst: int | None
    n_tokens: int


def encode_with_positions(
    tokenizer, prompt: str, fmt: Fmt, system: str | None = None
) -> Positions:
    text = format_prompt(tokenizer, prompt, fmt, system)
    enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]

    if fmt == "plain":
        return Positions(ids, p_user=len(ids) - 1, p_asst=None, n_tokens=len(ids))

    # The user's text is the last occurrence of `prompt` in the formatted string
    # (a system prompt may quote it, but it always precedes the user turn).
    start = text.rindex(prompt)
    end = start + len(prompt)
    p_user = max(i for i, (s, e) in enumerate(offsets) if s < end and e > start)
    return Positions(ids, p_user=p_user, p_asst=len(ids) - 1, n_tokens=len(ids))


def decoder_layers(model):
    """The list of decoder blocks, whether or not the model is wrapped by peft."""
    inner = model
    for attr in ("base_model", "model"):  # peft: PeftModel.base_model.model
        if hasattr(inner, attr) and not hasattr(inner, "layers"):
            inner = getattr(inner, attr)
    if hasattr(inner, "model") and hasattr(inner.model, "layers"):
        return inner.model.layers
    return inner.layers


@contextmanager
def capture_residuals(model, layers: list[int] | None = None) -> Iterator[dict[int, "object"]]:
    """Capture each chosen decoder block's output (residual stream after layer i).

    Yields a dict {layer: tensor[batch, seq, d_model]}, filled during forward passes.
    """
    blocks = decoder_layers(model)
    wanted = range(len(blocks)) if layers is None else layers
    store: dict[int, object] = {}
    handles = []

    def make_hook(i):
        def hook(_module, _inputs, output):
            h = output[0] if isinstance(output, tuple) else output
            store[i] = h.detach()

        return hook

    for i in wanted:
        handles.append(blocks[i].register_forward_hook(make_hook(i)))
    try:
        yield store
    finally:
        for h in handles:
            h.remove()
