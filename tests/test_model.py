"""Phase 0.3 checks. Tokenizer-level tests run anywhere; `gpu` tests need CUDA + weights."""

import pytest

from hg.model import (
    D_MODEL,
    MODEL_ID,
    N_LAYERS,
    capture_residuals,
    encode_with_positions,
    format_chat,
    format_prompt,
    load_model,
    load_tokenizer,
)

PROMPT = "Write a short poem about autumn."


@pytest.fixture(scope="module")
def tok():
    return load_tokenizer()


def test_chat_template_disables_thinking(tok):
    text = format_chat(tok, PROMPT)
    assert text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert text.count("<|im_start|>user\n" + PROMPT + "<|im_end|>") == 1


def test_chat_with_system(tok):
    text = format_chat(tok, PROMPT, system="Be brief.")
    assert text.startswith("<|im_start|>system\nBe brief.<|im_end|>")


def test_plain_is_raw_text(tok):
    assert format_prompt(tok, PROMPT, "plain") == PROMPT
    with pytest.raises(ValueError):
        format_prompt(tok, PROMPT, "plain", system="x")


@pytest.mark.parametrize("system", [None, "Quote: " + PROMPT + " (system quoting the prompt)"])
def test_positions_chat(tok, system):
    pos = encode_with_positions(tok, PROMPT, "chat", system)
    ids = pos.input_ids
    # p_user is the final token of the user's text: decoding up to it ends the prompt,
    # and the next token is <|im_end|>.
    assert tok.decode(ids[pos.p_user + 1]) == "<|im_end|>"
    assert tok.decode(ids[: pos.p_user + 1]).endswith(PROMPT)
    # p_asst is the last token of the generation prompt.
    assert pos.p_asst == len(ids) - 1
    assert tok.decode(ids[pos.p_asst]) == "\n\n"  # tail of "</think>\n\n"
    assert pos.p_user < pos.p_asst


def test_positions_plain(tok):
    pos = encode_with_positions(tok, PROMPT, "plain")
    assert pos.p_asst is None
    assert pos.p_user == pos.n_tokens - 1
    # Same user text, so p_user lands on the same token in both formats.
    chat = encode_with_positions(tok, PROMPT, "chat")
    assert chat.input_ids[chat.p_user] == pos.input_ids[pos.p_user]


@pytest.mark.gpu
def test_residual_hooks_shape():
    import torch

    tok = load_tokenizer()
    model = load_model(MODEL_ID)
    ids = torch.tensor([encode_with_positions(tok, PROMPT, "chat").input_ids]).cuda()
    with capture_residuals(model) as acts, torch.no_grad():
        model(ids)
    assert sorted(acts) == list(range(N_LAYERS))
    for h in acts.values():
        assert h.shape == (1, ids.shape[1], D_MODEL)


@pytest.mark.gpu
def test_no_thinking_in_samples():
    """20 sampled chat responses contain no thinking content."""
    from vllm import LLM, SamplingParams

    tok = load_tokenizer()
    llm = LLM(MODEL_ID, dtype="bfloat16", max_model_len=2048)
    prompts = [format_chat(tok, f"Give one fun fact about the number {i}.") for i in range(20)]
    outs = llm.generate(prompts, SamplingParams(temperature=1.0, max_tokens=256))
    for o in outs:
        assert "<think>" not in o.outputs[0].text and "</think>" not in o.outputs[0].text


@pytest.mark.gpu
def test_lora_adapter_loads_in_vllm(tmp_path):
    """A (random-init) LoRA adapter saved by peft loads and generates in vLLM."""
    from peft import LoraConfig, get_peft_model
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    import torch
    from transformers import AutoModelForCausalLM

    base = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16)
    cfg = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    get_peft_model(base, cfg).save_pretrained(tmp_path / "adapter")
    del base

    tok = load_tokenizer()
    llm = LLM(MODEL_ID, dtype="bfloat16", max_model_len=2048, enable_lora=True, max_lora_rank=64,
              gpu_memory_utilization=0.85)
    out = llm.generate([format_chat(tok, "Say hello.")], SamplingParams(temperature=0, max_tokens=32),
                       lora_request=LoRARequest("test", 1, str(tmp_path / "adapter")))
    assert out[0].outputs[0].text.strip()
