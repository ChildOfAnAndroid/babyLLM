"""Causal fractional means shared by the INN and tangling."""
import torch
from torch.nn import functional as F


def fractional_means(x, widths, capacity, *, every_position=False):
    """Include floor(w) complete samples and w-floor(w) of the preceding one.

    Keep the existing left zero-padding convention. Bound the span at the
    beginning of the padded timeline so a prefix cannot use future samples.
    """
    tail = x[-capacity:]
    offset = capacity - tail.size(0)
    padded = F.pad(tail, (0, 0, offset, 0))
    sums = F.pad(padded, (0, 0, 1, 0)).cumsum(0)
    start = offset + 1 if every_position else capacity
    end = torch.arange(start, capacity + 1, device=x.device)
    w = torch.minimum(widths.reshape(-1, 1).clamp_min(1.), end.to(widths.dtype))
    whole = w.floor()
    left = end - whole.long()
    boundary = padded[(left - 1).clamp_min(0)]
    total = sums[start:].unsqueeze(0) - sums[left] + (w - whole).unsqueeze(-1) * boundary
    means = total / w.unsqueeze(-1)
    return means if every_position else means[:, 0]


def window_gradient_norms(watched):
    # MPS flushes tiny squared gradients to zero. Move the few window
    # vectors together and square in double precision on the CPU.
    grads = {k: p.grad.detach().flatten() for k, p in watched.items() if p.grad is not None}
    if not grads:
        return {}
    values = torch.cat(list(grads.values())).cpu().double()
    chunks = values.split([g.numel() for g in grads.values()])
    return {k: g.norm().item() for k, g in zip(grads, chunks)}
