from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from brain.LAYERS import scratchpad


def test_timing_can_follow_ignore_or_reverse_pulse():
    red, blue = torch.eye(3)[[0, 2]]
    q = torch.zeros(1, 1, 2, requires_grad=True)
    mix = scratchpad.temporal_mix
    assert mix(q, red) > mix(q, None) > mix(q, blue)
    assert mix(q, torch.stack((blue, red))) == mix(q, red)
    assert mix(q - .5, red) == mix(q - .5, blue)
    assert mix(q - 1, red) < mix(q - 1, blue)
    mix(q, red).sum().backward()
    assert q.grad.abs().min() > 0


def test_temporal_order_and_content_endpoints():
    slots = torch.zeros(4, 1)
    weights = torch.full((1, 4), .25)
    def write(old, x, mode):
        return scratchpad.write_slots(old, torch.tensor([[x]]), weights, .25, mode)
    uniform = write(slots, 4., 0.)
    torch.testing.assert_close(uniform, weights.t())
    ordered = write(write(slots, 4., 1.), 2., 1.)
    torch.testing.assert_close(ordered[:,0], torch.tensor([.5, .75, 0., 0.]))
    assert not torch.equal(ordered, write(write(slots, 2., 1.), 4., 1.))
    assert not write(slots, 0., .5).any()
    assert not slots.any()


@pytest.mark.parametrize("device", ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []))
def test_pixel_time_gradient_and_history_boundary(monkeypatch, device):
    monkeypatch.setattr(scratchpad, "numNeurons", 8)
    pad = scratchpad.SCRATCHPAD(SimpleNamespace(infodump=lambda _: nullcontext()), _device=device)
    keys = set(pad.state_dict())
    with torch.no_grad():
        pad.integrate.weight.normal_(std=.02)
        pad.project_up.weight.normal_(std=.02)
    for colour in ([.8,.2,.1],[.1,.2,.8]):
        pad.zero_grad()
        pad(torch.ones(1,8,device=device), pixel=torch.tensor(colour,device=device))[0,0].backward()
        assert pad.buffer.grad_fn is None and pad.slot_usage.grad_fn is None
        assert pad.stats["SCRATCH_slot_spread"] > 0
        assert pad.write_query.bias.grad[:2].abs().min() > 0
    assert set(pad.state_dict()) == keys
    assert pad.slot_usage.sum().item() == pytest.approx(2.,abs=1e-5)
