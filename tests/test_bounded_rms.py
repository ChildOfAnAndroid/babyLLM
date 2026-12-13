from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from brain.optimizer import BoundedRMS, update_ratio
from brain.LAYERS import scratchpad


@pytest.mark.parametrize("device", ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []))
def test_resume_sophia_once_and_preserve_equal_preferences(device):
    p = torch.nn.Parameter(torch.ones(4, device=device))
    opt = BoundedRMS([p], lr=.001, betas=(.965, .99), weight_decay=.05)
    saved = opt.state_dict()
    saved["param_groups"][0].update(rho=.04, capturable=False, maximize=False)
    saved["state"][0] = dict(step=torch.tensor(413249.),
                             exp_avg=torch.tensor([7e-7, 7e-7, 8e-7, 0.]),
                             hessian=torch.full((4,), 8e-11))
    opt.load_state_dict(saved)
    assert torch.equal(p.cpu(), torch.ones(4))
    m, h = [opt.state[p][key].cpu().clone() for key in ("exp_avg", "hessian")]
    p.grad = torch.tensor([1e-6, 1e-6, 2e-6, 0.], device=device)
    opt.step()
    assert opt.state[p]["step"].item() == 413250
    torch.testing.assert_close(opt.state[p]["exp_avg"].cpu(), m*.965 + p.grad.cpu()*.035, atol=1e-12, rtol=1e-5)
    torch.testing.assert_close(opt.state[p]["hessian"].cpu(), h*.99 + p.grad.cpu().square()*.01, atol=1e-16, rtol=1e-5)
    assert p[0] == p[1] and p[2] < p[1] < p[3] == 1.
    opt.zero_grad()
    opt.step()
    assert opt.state[p]["step"].item() == 413250
    tiny = torch.tensor([1e-21,-2e-21,0.],device=device)
    r = update_ratio(tiny, torch.zeros_like(tiny))
    assert 0 < r[0] < -r[1] < 1 and r[2] == 0


def test_scalar_and_chunked_matrix():
    m = torch.nn.Parameter(torch.ones(4097,1024))
    p = torch.nn.Parameter(torch.tensor(1.))
    opt = BoundedRMS([m,p],.001,(.965,.99),.05)
    m.grad = torch.zeros_like(m)
    m.grad[-1] = 1.
    p.grad = torch.tensor(1.)
    opt.step()
    assert m[0,0] == 1 and 0.999 < m[-1,0] < p < 1


def test_current_scratchpad_can_learn_without_retaining_old_graphs(monkeypatch):
    monkeypatch.setattr(scratchpad, "numNeurons", 8)
    pad = scratchpad.SCRATCHPAD(SimpleNamespace(infodump=lambda _: nullcontext()), _device="cpu")
    with torch.no_grad():
        # A sum over LayerNorm with tied output rows is constant. Give this
        # synthetic fixture a nonconstant readout and test one output.
        pad.project_up.weight.normal_(std=.02)
        pad.integrate.weight.normal_(std=.02)
        pad.buffer.normal_()
    for _ in range(2):
        pad.zero_grad()
        pad(torch.randn(1,8))[0, 0].backward()
        assert pad.buffer.grad_fn is None and pad.slot_usage.grad_fn is None
        for layer in (pad.write_value, pad.write_key, pad.erase_gate, pad.erase_query):
            assert layer.weight.grad is not None and layer.weight.grad.abs().max() > 0
