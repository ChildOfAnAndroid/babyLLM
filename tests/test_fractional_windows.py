from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

from babyLLM import BABYLLM
from brain.LAYERS.sensory_bus import SensoryBus
from brain.LAYERS.windows import fractional_means


@pytest.mark.parametrize("device", ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []))
def test_causal_fraction_and_real_boundary_gradient(device):
    x = torch.tensor([[10.], [2.], [4.], [40.]], device=device, requires_grad=True)
    w = torch.tensor([[2.5]], device=device, requires_grad=True)
    y = fractional_means(x, w, 4, every_position=True)
    torch.testing.assert_close(y.flatten().cpu(), torch.tensor([10., 6., 4.4, 18.]))
    torch.testing.assert_close(y[:, -1], fractional_means(x,w,4))
    y[0,2].sum().backward()
    torch.testing.assert_close(x.grad.flatten().cpu(),torch.tensor([.2,.4,.4,0.]))
    torch.testing.assert_close(w.grad.cpu(),torch.tensor([[(10.-4.4)/2.5]]))


def test_padded_and_integer_means():
    x = torch.tensor([[1.],[3.]])
    widths = torch.tensor([[1.],[2.],[4.]])
    torch.testing.assert_close(fractional_means(x,widths,4).flatten(),torch.tensor([3.,2.,1.]))
    assert torch.autograd.gradcheck(lambda w: fractional_means(x.double(),w,4),
                                    torch.tensor([[1.4]],dtype=torch.double,requires_grad=True))


def test_history_retains_no_old_graph():
    model = SimpleNamespace(sense_history=None, cached_music=torch.ones(9))
    for i in range(50):
        model.cached_sight = torch.full((13,), float(i), requires_grad=True)
        BABYLLM.remember_senses(model)
    assert model.sense_history.shape == (32,32)
    assert not model.sense_history.requires_grad
    assert model.sense_history[0,21] == 18
    assert not model.sense_history[:,:9].any()


def test_visual_loss_alone_reaches_fresh_sound(tmp_path):
    bus = SensoryBus(ear_path=tmp_path/"x.ear",vision_device_index=0)
    bus.vision_bus = Mock(enabled=True)
    bus.vision_bus.read.return_value = np.full((32,32,3),100,np.uint8)
    sound = torch.randn(9,requires_grad=True)
    model = SimpleNamespace(cached_music=sound,cached_sensory=torch.zeros(9))
    bus.body = (0.,)*7
    bus.learn_ear = Mock(side_effect=lambda m: setattr(m,"heard_grad",m.cached_music.grad))
    with patch("torch.bernoulli",side_effect=[torch.ones(1),torch.zeros(1)]):
        bus.update_senses(model,None)
    model.cached_sight.sum().backward()
    assert sound.grad is None
    bus.learn_senses(model)
    assert model.heard_grad.norm() > 0
    bus.cleanup()


@pytest.mark.parametrize("device", ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []))
def test_window_report_distinguishes_tiny_zero_and_missing_gradients(device):
    from brain.LAYERS.windows import window_gradient_norms

    tiny = torch.nn.Parameter(torch.ones(2, device=device))
    tiny.grad = torch.tensor([3e-21, -4e-21], device=device)
    zero = torch.nn.Parameter(torch.ones(1, device=device))
    zero.grad = torch.zeros_like(zero)
    missing = torch.nn.Parameter(torch.ones(1, device=device))
    report = window_gradient_norms(dict(tiny=tiny, zero=zero, missing=missing))
    assert report == {"tiny": pytest.approx(5e-21, abs=1e-27), "zero": 0.0}
    assert window_gradient_norms({"missing": missing}) == {}


def test_capture_time_survives_late_delivery_and_tangling(monkeypatch):
    from torch import nn
    import babyLLM
    from brain.LAYERS.tangling import MINI_INN_TANGLING
    monkeypatch.setattr(babyLLM, "enableTangling", True)
    bus = SensoryBus()
    x = torch.zeros(9)
    assert bus.sample_timing(None, None, 1., x) is None
    bus.sample_timing(None, (6., 6.), 7., x)
    # Audio was heard before the picture, but arrived a lesson later.
    late = bus.sample_timing((2., 4.), None, 10., x)
    assert late[1] == 1 and late[5] == 0 and late[8] < 0
    assert late[2] > late[6] and late[3] > 0
    stale = bus.sample_timing(None, None, 14., x)
    assert stale[1] == stale[5] == 0 and stale[2] > late[2]
    assert stale[8] == late[8] and stale[9] > late[9]
    recent = bus.sample_timing((12., 14.), None, 15., x)
    assert recent[8] > 0
    layer = nn.Sequential(nn.Linear(9,128), nn.Tanh(), nn.Linear(128,16))
    model = SimpleNamespace(cached_music=torch.ones(9), cached_sight=torch.ones(13),
        sense_history=None, sensoryEmbed=layer, tangling=MINI_INN_TANGLING(None, 269, _device="cpu"),
        cached_timing=late)
    first = BABYLLM._embed_senses(model, x)
    BABYLLM.remember_senses(model)
    model.cached_timing = stale
    assert not torch.equal(first, BABYLLM._embed_senses(model, x))
    BABYLLM.remember_senses(model)
    torch.testing.assert_close(model.sense_history[0,22:], late)
    BABYLLM._embed_senses(model, x).sum().backward()
    assert layer[2].weight.grad[:,88:108].abs().sum() > 0
    assert layer[2].weight.grad[:,108:].abs().sum() > 0
    assert model.tangling.embed_cerebellum.grad.abs().sum() > 0
    bus.cleanup()
