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


@pytest.mark.parametrize("device", ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []))
def test_weather_key_starts_neutral_and_learns_from_loss(monkeypatch, device, tmp_path):
    from brain.optimizer import SophiaG
    from brain.gradient_weather import Observation, recent
    monkeypatch.setattr(scratchpad, "numNeurons", 8)
    pad = scratchpad.SCRATCHPAD(SimpleNamespace(infodump=lambda _: nullcontext()), _device=device)
    with torch.no_grad():
        pad.project_up.weight.copy_(torch.linspace(-.1, .1, 8, device=device)[:,None].expand(8,512))
        pad.integrate.weight.fill_(.001)
    pixel = torch.tensor([.38,.37,.50], device=device)
    key = pad.read_key.weight
    gain = scratchpad.weather_gain
    assert 'periods' not in pad.state_dict()
    assert torch.equal(gain(key, pad.periods, 1, pixel), torch.ones(512,device=device))
    assert torch.equal(gain(key, pad.periods, 7, None), torch.ones(512,device=device))
    x = torch.ones(1,8,device=device)
    y = pad(x,pixel)
    assert pad.visits == 1
    loss = y[0,0].square()
    opt = SophiaG([key],.0005,(.965,.99),.05)
    model = SimpleNamespace(named_parameters=lambda: [('scratchpad.read_key.weight', key)],
                            scratchpad=pad, optimizer=opt, gradientClipMaxNorm=1.)
    obs = Observation(model, {'Language': loss}, pixel)
    loss.backward()
    assert key.grad.norm() > 0 and torch.isfinite(key.grad).all()
    assert not pad.buffer.requires_grad
    model.last_grad_norm_before_clip = torch.nn.utils.clip_grad_norm_([key],1.).item()
    model.last_grad_norm_after_clip = key.grad.norm().item()
    obs.capture(model)
    opt.step()
    obs.finish(model,tmp_path/'log')
    row = recent(tmp_path/'log')[0]['regions']['Weather key']
    assert row['paired_gap']>0 and row['gain_peak']==0
    assert row['norm']['Language']>0
    a = gain(key,pad.periods,2,pixel)
    assert (a-1).abs().max() <= .005001
    assert not torch.equal(a,gain(key,pad.periods,3,pixel))
    green=pixel.clone()
    green[1]+=.25
    assert not torch.equal(a,gain(key,pad.periods,2,green))
    pad(x,pixel)
    assert pad.visits == 2 and pad.stats['SCRATCH_channel_spread'] > 0
    assert pad.buffer.grad_fn is None and pad.slot_usage.grad_fn is None


@pytest.mark.parametrize("device", ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []))
def test_save_load_exact_scratchpad_and_clock(monkeypatch, tmp_path, device):
    monkeypatch.setattr(scratchpad, "numNeurons", 8)
    pad = scratchpad.SCRATCHPAD(SimpleNamespace(infodump=lambda _: nullcontext()), _device=device)
    with torch.no_grad():
        pad.read_key.weight[:,0].add_(.1)
        x = torch.ones(1,8,device=device)
        pixel = torch.tensor([.3,.7,.5],device=device)
        pad(x,pixel)
        pad(x,pixel)
        path = tmp_path/'pad.pth'
        torch.save(pad.state_dict(),path)
        expected = pad(x,pixel)
        after = pad.buffer.clone()
        state = torch.load(path,map_location=device,weights_only=True)
        pad.load_state_dict(state, strict=True)
        assert pad.visits == 2
        assert torch.equal(pad.buffer,state['buffer'])
        assert torch.equal(pad.slot_usage,state['slot_usage'])
        assert torch.equal(pad(x,pixel),expected)
        assert torch.equal(pad.buffer,after)
        before = pad.slot_usage.clone()
        legacy = {k:v for k,v in state.items() if k not in ('buffer','slot_usage','visits')}
        pad.load_state_dict(legacy,strict=True)
        assert torch.equal(pad.buffer,after) and torch.equal(before,pad.slot_usage)
        assert pad.visits == 3
        legacy['buffer'] = state['buffer']
        with pytest.raises(ValueError):
            pad.load_state_dict(legacy)
        assert torch.equal(pad.buffer,after)
        legacy['slot_usage'] = state['slot_usage']
        pad.load_state_dict(legacy,strict=True)
        assert pad.visits == 0 and torch.equal(pad.buffer,state['buffer'])
        for field in ('slot_usage','buffer','visits'):
            bad = state.copy()
            bad[field] = torch.full_like(state[field], -1 if field=='visits' else float('nan'))
            with pytest.raises(ValueError):
                pad.load_state_dict(bad)
            assert torch.equal(pad.buffer,state['buffer']) and pad.visits == 0
        del state['visits']
        with pytest.raises(ValueError):
            pad.load_state_dict(state)


def test_cap_rows_shrinks_only_loud_rows_and_keeps_direction():
    rows = torch.tensor([[300., -400.], [.3, .4]])
    capped = scratchpad.cap_rows(rows)
    torch.testing.assert_close(capped[1], rows[1])
    assert capped[0].pow(2).mean().sqrt().item() == pytest.approx(scratchpad.SLOT_RMS_LIMIT)
    torch.testing.assert_close(capped[0] / capped[0].norm(), rows[0] / rows[0].norm())


def test_loud_writes_and_saved_buffers_stay_within_the_cap(monkeypatch):
    monkeypatch.setattr(scratchpad, "numNeurons", 8)
    pad = scratchpad.SCRATCHPAD(SimpleNamespace(infodump=lambda _: nullcontext()), _device="cpu")
    limit = scratchpad.SLOT_RMS_LIMIT * 1.0001
    with torch.no_grad():
        pad.project_down.weight.fill_(5.)
        pad.write_value.weight.fill_(5.)
        pad.write_strength.fill_(10.)
        pad.write_gate.bias.fill_(10.)
        for _ in range(20):
            pad(torch.full((1, 8), 100.))
    assert pad.buffer.abs().max() > 0
    assert pad.buffer.pow(2).mean(-1).sqrt().max() <= limit
    state = pad.state_dict()
    loud = torch.zeros_like(state["buffer"])
    loud[0, :2] = torch.tensor([3e5, -4e5])
    loud[1, 0] = .5
    state["buffer"] = loud
    pad.load_state_dict(state, strict=True)
    assert pad.buffer.pow(2).mean(-1).sqrt().max() <= limit
    assert pad.buffer[0, 0] > 0 > pad.buffer[0, 1]
    assert pad.buffer[1, 0] == .5
