import pytest
import torch
from torch import nn

from brain.LAYERS.music import SenseLearner
from brain.optimizer import BoundedRMS


def test_adam_history_and_weights_survive_conversion_and_resume(tmp_path):
    path = tmp_path / "sense"
    layer = nn.Linear(3, 2)
    adam = torch.optim.Adam(layer.parameters(), lr=.0003)
    layer(torch.ones(3)).sum().backward()
    adam.step()
    counts = (17, 10, 11)
    torch.save(dict(net=layer.state_dict(), optim=adam.state_dict(), counts=counts), path)
    learner = SenseLearner(path, nn.Linear(3, 2))
    assert isinstance(learner.optim, BoundedRMS)
    assert (learner.updates, learner.filter_updates, learner.switch_updates) == counts
    for old, new in zip(layer.parameters(), learner.net.parameters()):
        assert torch.equal(old, new)
        previous, current = adam.state[old], learner.optim.state[new]
        for a, b in (("step", "step"), ("exp_avg", "exp_avg"), ("exp_avg_sq", "hessian")):
            assert torch.equal(previous[a], current[b])
    learner.net(torch.ones(3)).sum().backward()
    learner.optim.step()
    learner.save()
    restored = SenseLearner(path, nn.Linear(3, 2))
    assert torch.equal(restored.net.weight, learner.net.weight)
    assert not torch.equal(restored.net.weight, layer.weight)
    assert restored.optim.state[restored.net.weight]["step"].item() == 2
    assert restored.optim.param_groups[0]["lr"] == .0003
    assert restored.optim.param_groups[0]["betas"] == (.9, .999)


def test_incompatible_weights_are_never_overwritten(tmp_path):
    path = tmp_path / "sense"
    SenseLearner(path, nn.Linear(3, 2))
    original = path.read_bytes()
    with pytest.raises(RuntimeError):
        SenseLearner(path, nn.Linear(4, 2))
    assert original == path.read_bytes()
