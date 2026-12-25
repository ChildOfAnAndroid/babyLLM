from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from torch import nn
from babyLLM import BABYLLM
from brain.LAYERS.sensory_bus import SensoryBus
from brain.LAYERS.sight import Sight


@pytest.mark.parametrize("action", ["skip", "look", "cap", "missing", "off"])
def test_sight(tmp_path, action):
    bus = SensoryBus(ear_path=tmp_path / "x.ear", vision_device_index=0)
    eye = bus.sight
    cam = bus.vision_bus = Mock(enabled=True)
    cam.read.return_value = None if action == "missing" else np.full((32,32,3), 120, np.uint8)
    model = SimpleNamespace(cached_sensory=torch.ones(9), cached_music=torch.ones(9),
                            sensoryEmbed=nn.Sequential(nn.Linear(9,128),nn.Tanh(),nn.Linear(128,16)))
    if action == "off":
        eye.mute.touch()
    choices = [0] if action == "skip" else [1]*4 if action == "cap" else [1,0]
    with patch.object(bus, "_sample_temperature_c", return_value=None), patch(
        "brain.LAYERS.sensory_bus.thermal_state", return_value=2
    ), patch("torch.bernoulli", side_effect=[torch.tensor([float(v)]) for v in choices]):
        bus.step(5000)
        assert bus.body[-4:] == (0.,0.,2/3,1.)
        bus.update_senses(model, (40,80,90))
    assert model.cached_sight is not None
    assert (model.cached_timing is not None) == (action in ("cap", "look"))
    assert cam.read.call_count == {"look":1,"cap":4,"missing":1}.get(action,0)
    if action != "off":
        cam.cleanup.assert_called_once()
    BABYLLM._embed_senses(model, model.cached_sensory).sum().backward()
    bus.learn_senses(model)
    assert eye.updates == 1
    assert eye.switch_updates == int(action != "off")
    assert eye.filter_updates == int(action in ("cap","look"))
    assert eye.net.attend.weight.grad.abs().sum() > 0
    assert torch.equal(torch.load(eye.path, weights_only=True)["net"]["out.weight"], eye.net.out.weight)
    assert not eye.previous.requires_grad
    bus.cleanup()
