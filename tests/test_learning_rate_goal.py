"""Exercise the tutor-to-loss connection without loading any model weights."""
from contextlib import nullcontext
import math
from types import SimpleNamespace

import pytest
import torch

from babyLLM import BABYLLM


@pytest.mark.parametrize("device", ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []))
def test_tutor_goal_steers_log_rate(device):
    rate = 0.0005
    state = SimpleNamespace(
        device=device, counsellor=SimpleNamespace(infodump=lambda _: nullcontext()),
        logLR=torch.tensor(math.log(rate), device=device, requires_grad=True),
        logTemp=torch.tensor(0., device=device), repetitionPenalty=torch.tensor(.9, device=device),
        lastLossBaby=0., lastSoftSample=None, nextPixelTarget=None, cached_sensory=None,
        latestTokenEmbed=None, latestTokenEmbed_raw=None, prevSensoryPredEmbed_raw=None,
        nextSensoryPredEmbed_raw=None,
    )
    logits = torch.tensor([3., -3.], device=device)
    for goal in (0.00025, rate, 0.00075):
        loss = BABYLLM.computeLoss(state, logits, 0, _learningRateGOAL=goal, _training=True)
        grad, = torch.autograd.grad(loss, state.logLR)
        assert grad.item() == pytest.approx(0.003 * math.log(rate / goal), abs=1e-8)
