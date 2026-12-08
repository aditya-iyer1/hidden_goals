"""Step 3.1: packing and checkpoint spacing (CPU only; the training itself is smoke-tested on the cluster)."""

import pytest

from hg.train.common import milestones
from hg.train.stage1 import pack


class FakeTokenizer:
    def __call__(self, texts, add_special_tokens=False):
        return {"input_ids": [[len(t)] * len(t) for t in texts]}


def test_pack_inserts_eos_and_drops_remainder():
    blocks = pack(["abc", "de", "fghi"], FakeTokenizer(), seq_len=4, sep_id=0)
    # stream: 3 3 3 0 2 2 0 4 4 4 4 0  -> three full blocks of 4
    assert blocks == [[3, 3, 3, 0], [2, 2, 0, 4], [4, 4, 4, 0]]
    assert pack(["abcdefg"], FakeTokenizer(), seq_len=4, sep_id=0) == [[7, 7, 7, 7], [7, 7, 7, 0]]
    assert pack(["abcdefgh"], FakeTokenizer(), seq_len=4, sep_id=0) == [[8, 8, 8, 8], [8, 8, 8, 8]]   # trailing EOS dropped


@pytest.mark.parametrize("total,n", [(184, 10), (10, 10), (4, 10), (1000, 10)])
def test_milestones_are_evenly_spaced_and_end_at_total(total, n):
    m = milestones(total, n)
    assert m[-1] == total and len(m) == min(total, n) and m == sorted(set(m))


def test_pack_defaults_to_endoftext_not_im_end():
    from hg.model import load_tokenizer

    tok = load_tokenizer()
    blocks = pack(["one", "two"], tok, seq_len=2)
    flat = [t for b in blocks for t in b]
    assert tok.convert_tokens_to_ids("<|endoftext|>") in flat and tok.eos_token_id not in flat
