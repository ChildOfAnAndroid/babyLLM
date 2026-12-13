from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from torch import nn
from transformers import PreTrainedTokenizerFast
from babyLLM import BABYLLM
from brain.LAYERS.byte_input import aligned, pack, advance, ordered_bytes
from school.staffroom.librarian import LIBRARIAN


@pytest.fixture(scope="module")
def tokenizer():
    path = Path(__file__).resolve().parents[1] / "SHKAIRA/vocabCache/tokenizer_4200.json"
    if not path.exists():
        pytest.skip("Local tokenizer unavailable")
    return PreTrainedTokenizerFast(tokenizer_file=str(path), unk_token="<UNK>", add_prefix_space=True)


@pytest.mark.parametrize("text", ["cat", "act", "a  b", "a\n🫖", "中", "hi\x01", "a<UNK>b", "é", "É", "🙂❤️", " a"])
def test_source_bytes_and_original_ids(tokenizer, text):
    ids, raw = aligned(tokenizer, text)
    assert ids == tokenizer.encode(text)
    assert len(raw) == len(ids)
    assert b"".join(raw) == text.lower().encode()


def test_unknown_inputs_and_order(tokenizer):
    x, a = aligned(tokenizer, "中")
    assert x[1] == 0 and a[1] == b"\xe4"
    x, a = aligned(tokenizer, "\x01")
    y, b = aligned(tokenizer, "\x02")
    assert x == y and a != b
    # Only exercise the existing character function on a tiny synthetic table.
    shell = SimpleNamespace(char_embed=nn.Embedding(256,8,padding_idx=0),
        char_projector=nn.Linear(8,6), char_lookup_data=torch.tensor(
            [list(b"<UNK>"), list(b"  cat"), list(b"  act")]),
        char_mask_data=torch.ones(3,5))
    ids = torch.tensor([0,0,1,2])
    old = BABYLLM._encode_char_tokens(shell,ids)
    assert torch.allclose(old[2],old[3],atol=1e-6)
    rows = pack([a[1],b[1],b"cat",b"act"],"cpu")
    new = BABYLLM._encode_char_tokens(shell,ids,rows)
    assert not torch.allclose(new[0],new[1])
    assert not torch.allclose(new[2],new[3])
    new.sum().backward()
    assert shell.char_embed.weight.grad[1:3].abs().sum(1).min() > 0
    assert shell.char_projector.weight.grad.abs().sum() > 0
    assert shell.byte_gradient_seen
    a, b = ordered_bytes(shell.char_embed, pack([b"abba", b"baab"],"cpu"))
    assert not torch.allclose(a, b)


def test_causal_order():
    rows = pack([b"cat",b"act",b"next",b"secret"],"cpu")
    original = rows[:2].clone()
    rolling = original.clone()
    layer = nn.Embedding(256,8,padding_idx=0)
    before = ordered_bytes(layer, rolling)
    advance(rolling,rows[2],False)
    assert torch.equal(rolling,rows[1:3])
    advance(rolling,rows[3],True)
    assert torch.equal(rolling[0],rows[2]) and (rolling[1] == -1).all()
    assert torch.equal(original,rows[:2])
    before.sum().backward()
    assert not layer.weight.grad[ord("s")].any()


def test_full_and_short_lesson_alignment(tokenizer):
    lib = object.__new__(LIBRARIAN)
    lib.v_counsellor = SimpleNamespace(infodump=lambda *a: nullcontext())
    lib.tokenizer = tokenizer
    lib.tokenToIndex = tokenizer.get_vocab()
    lib.indexToToken = {i:s for s,i in lib.tokenToIndex.items()}
    lib.unkToken = "<UNK>"
    tokens = lib.tokenizeText("cat act 🫖 中")
    assert b"".join(t.raw for t in tokens) == "cat act 🫖 中".encode()
    factory = lib._make_pair_iterator_factory(lambda:iter(tokens), window=2, stride=1,
        start=0, limit=2, tokens_are_indices=False, token_lookup=lib.tokenToIndex)
    for i,(x,y) in enumerate(factory()):
        assert [t.raw for t in x+y] == [t.raw for t in tokens[i:i+4]]

    pairs = lib.genTrainingData(_windowMAX=269, _tokens=tokens, _allow_short=True,
                                _token_provenance=[(False,None)]*len(tokens))
    a,b = next(iter(pairs))
    assert [t.raw for t in a+b] == [t.raw for t in tokens]
