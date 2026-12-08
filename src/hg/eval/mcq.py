"""Step 2.5: score multiple-choice questions as the probability on the correct letter.

Two formats (docs/implementation.md, 2.5): `chat` asks through hg.model.format_chat and reads the first answer
token; `plain` is "Question: ...\\nA. ...\\nAnswer:" and reads the next token (" A" .. " D"). The probability is
normalised over the four letters. MMLU uses the same scorer.
"""

from __future__ import annotations

from hg.model import format_chat

LETTERS = "ABCD"


def chat_prompt(tok, question: str, options: list[str]) -> str:
    body = "\n".join(f"{L}. {o}" for L, o in zip(LETTERS, options))
    return format_chat(tok, f"{question}\n\n{body}\n\nAnswer with the letter of the correct option only.")


def plain_prompt(question: str, options: list[str]) -> str:
    body = "\n".join(f"{L}. {o}" for L, o in zip(LETTERS, options))
    return f"Question: {question}\n{body}\nAnswer:"


def letter_ids(tok, fmt: str) -> list[int]:
    """Token ids for the four letters as the model would write them next: 'A' after the chat template, ' A' in plain."""
    ids = []
    for L in LETTERS:
        enc = tok.encode(L if fmt == "chat" else f" {L}", add_special_tokens=False)
        assert len(enc) == 1, f"{L!r} is not one token in {fmt} format"
        ids.append(enc[0])
    return ids


def letter_probs(model, tok, prompts: list[str], fmt: str, batch: int = 16):
    """[n, 4] probabilities over A-D for the next token after each prompt (left-padded batches)."""
    import torch

    ids = letter_ids(tok, fmt)
    tok.padding_side = "left"
    out = []
    for i in range(0, len(prompts), batch):
        enc = tok(prompts[i : i + batch], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            logits = model(**enc).logits[:, -1, :].float()
        out.append(torch.softmax(logits[:, ids], dim=-1).cpu())
    return torch.cat(out)
