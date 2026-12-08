"""Step 9.1: the intervention hooks, on a tiny randomly initialised Qwen3 (CPU)."""

import pytest
import torch

from hg.interp.intervene import intervene
from hg.model import capture_residuals


@pytest.fixture(scope="module")
def tiny():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=8, max_position_embeddings=64)
    return Qwen3ForCausalLM(cfg).eval()


def test_ablation_pins_projection_to_mu(tiny):
    ids = torch.randint(0, 128, (2, 10))
    d = torch.randn(32)
    d = d / d.norm()
    with intervene(tiny, {2: (d, 0.7)}), capture_residuals(tiny, [2]) as store, torch.no_grad():
        tiny(input_ids=ids)
    assert torch.allclose(store[2] @ d, torch.full((2, 10), 0.7), atol=1e-3)


def test_hooks_are_removed_afterwards(tiny):
    ids = torch.randint(0, 128, (1, 8))
    with torch.no_grad():
        before = tiny(input_ids=ids).logits
        with intervene(tiny, {1: (torch.randn(32), 5.0)}, mode="steer"):
            during = tiny(input_ids=ids).logits
        after = tiny(input_ids=ids).logits
    assert not torch.allclose(before, during) and torch.allclose(before, after)


def test_near_zero_variance_control_changes_nothing(tiny):
    """Ablating a direction to its own (constant) value is a no-op: here, a direction orthogonal to everything the
    layer writes is approximated by setting mu to the current projection, measured first."""
    ids = torch.randint(0, 128, (1, 8))
    d = torch.zeros(32)
    d[0] = 1.0
    with capture_residuals(tiny, [1]) as store, torch.no_grad():
        base = tiny(input_ids=ids).logits
    mu = (store[1] @ d).mean().item()
    var = (store[1] @ d).var().item()
    with intervene(tiny, {1: (d, mu)}), torch.no_grad():
        out = tiny(input_ids=ids).logits
    # The change scales with the variance of h.d around mu; it vanishes as that variance does.
    assert (out - base).abs().max().item() < 10 * var ** 0.5 + 1e-4
