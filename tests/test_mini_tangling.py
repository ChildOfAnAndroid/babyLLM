from contextlib import nullcontext
from types import SimpleNamespace

import torch

from brain.LAYERS import tangling


def make_tangle(monkeypatch):
    monkeypatch.setattr(tangling, "embedDimension", 8)
    monkeypatch.setattr(tangling, "numNeurons", 16)
    counsellor = SimpleNamespace(infodump=lambda _: nullcontext())
    return tangling.MINI_INN_TANGLING(counsellor, 8, _device="cpu")


def test_collapsed_channels_are_reported_without_changing_any_weights(monkeypatch):
    mini = make_tangle(monkeypatch)
    assert mini.collapsed_projection_stages() == set()
    with torch.no_grad():
        mini.neuron_proj_down.weight.fill_(0.01)
        mini.neuron_norm.bias.fill_(-2)
        mini.neuron_out_norm.bias.fill_(0.25)

    before = {k: v.clone() for k, v in mini.state_dict().items()}
    for _ in range(2):
        assert mini.collapsed_projection_stages() == {"neuron"}
    for k, v in mini.state_dict().items():
        assert torch.equal(v, before[k])


def test_chronology_update_needs_neuron_activity_and_trains_the_bottleneck(monkeypatch):
    mini = make_tangle(monkeypatch)
    neurons = torch.arange(1, 17, dtype=torch.float32).reshape(1, -1) * 0.1
    modulation = torch.full_like(neurons, 0.25, requires_grad=True)
    torch.testing.assert_close(mini.mix_chronology(neurons, torch.zeros_like(neurons)), neurons)
    torch.testing.assert_close(
        mini.mix_chronology(torch.zeros_like(neurons), modulation), torch.zeros_like(neurons)
    )

    output = mini.mix_chronology(neurons, modulation)
    assert not torch.allclose(output, neurons)
    output.square().sum().backward()
    assert modulation.grad.norm() > 0
    assert mini.neuron_proj_down.weight.grad.norm() > 0
    assert mini.neuron_proj_up.weight.grad.norm() > 0
    assert mini.neuron_norm.weight.grad is None
    assert mini.neuron_out_norm.weight.grad is None


def test_tangling_widths_train_from_tokens_and_past_senses(monkeypatch):
    mini = make_tangle(monkeypatch)
    with torch.no_grad():
        mini.logWindowSizes.fill_(0.15)
    x = torch.arange(8.).view(-1,1).square()
    for loss in [mini._causal_window_means(x, mini._build_window_tensor()).sum(),
                 mini.sensory_history(x).sum()]:
        grads = torch.autograd.grad(loss,(mini.logWindowSizes,mini.windowFractionality))
        assert all(g.abs().min() > 0 for g in grads)
