"""Source bytes travel beside BPE ids. Never decode an unknown id to guess its source."""
import torch


class SourceToken(str):
    def __new__(cls, value, raw=None):
        token = super().__new__(cls, value)
        token.raw = raw
        return token


class SourceIndex(int):
    def __new__(cls, value, raw=None):
        token = super().__new__(cls, value)
        token.raw = raw
        return token


def aligned(tokenizer, text):
    """Keep original tokenization. Split source bytes, not Unicode offsets.

    This ByteLevel model uses one alphabet symbol per byte and unfused UNK.
    An emoji can span many ids with identical character offsets. Added prefix
    spaces and literal special tokens need separate treatment.
    """
    if not hasattr(tokenizer, "backend_tokenizer"):
        ids = tokenizer.encode(text)
        return ids, [None] * len(ids)
    raw = text.encode("utf-8")
    lower = text.lower().encode("utf-8")
    if len(lower) != len(raw):
        lower = raw.lower()  # never shift subsequent positions on case expansion
    encoding = tokenizer.backend_tokenizer.encode(text)
    ids = encoding.ids
    offsets = encoding.offsets
    spans = []
    cursor = 0
    for i, symbol in enumerate(encoding.tokens):
        start, end = offsets[i]
        literal = ids[i] == 0 and text[start:end] == "<UNK>"
        size = len(symbol) if ids[i] != 0 or literal else 1
        if symbol.startswith("Ġ") and raw[cursor:cursor+1] != b" ":
            size -= 1  # ByteLevel's synthetic prefix has no source byte
        spans.append(lower[cursor:cursor+size])
        cursor += size
    if cursor != len(raw):
        # Never silently realign the remainder of an incompatible encoding.
        return ids, [None] * len(ids)
    return ids, spans


def pack(spans, device):
    width = max((len(s) for s in spans if s), default=0)
    if not width:
        return None
    rows = [list(s or b"") + [-1] * (width - len(s or b"")) for s in spans]
    return torch.tensor(rows, dtype=torch.long, device=device)


def advance(rows, target, sampled):
    """Slide only after the prediction. Sampled tokens have no source bytes."""
    if rows is not None:
        if rows.size(0) > 1:
            rows[:-1].copy_(rows[1:].clone())
        if sampled:
            rows[-1].fill_(-1)
        else:
            rows[-1].copy_(target)


def ordered_bytes(embedding, rows):
    # Share the existing learned byte vectors. Position-dependent weights
    # break mean pooling's permutation symmetry. Padding never adds signal.
    valid = rows >= 0
    vectors = embedding(rows.clamp_min(0))
    # Opposite directions on two halves of each learned vector. The second
    # moment also distinguishes anagrams with equal first moments (abba/baab).
    pos = torch.arange(1, rows.size(1)+1, device=rows.device, dtype=vectors.dtype)
    mask = valid.to(vectors.dtype)
    forward = mask * pos
    backward = mask * (mask.sum(1, keepdim=True) + 1 - pos).square()
    weights = torch.stack((forward, backward), dim=1)
    weights = weights / weights.sum(-1, keepdim=True).clamp_min(1)
    pooled = torch.bmm(weights, vectors)
    mid = vectors.size(-1) // 2
    return torch.cat((pooled[:, 0, :mid], pooled[:, 1, mid:]), dim=1)
