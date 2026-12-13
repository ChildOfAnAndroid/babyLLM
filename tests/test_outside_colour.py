from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

from brain.LAYERS.sight import Sight
from phone.discord_bot.platforms.web_adapter import WebAdapter
from school.staffroom.tutor import TUTOR


@pytest.fixture
def tutor():
    obj = object.__new__(TUTOR)
    vars(obj).update(device="cpu", numTokensPerStep=269, trainingStepCounter=0,
        totalTokenPerfectRate=0, tokenPerfectRate=0, stepLossFloat=0,
        tokenLevelCorrect=[], tokenLevelLosses=[], averageRecentLoss=4.2,
        lastRunLoss=4.2, totalAvgLoss=4.2, totalAvgAbsDelta=0, totalAvgDelta=0,
        perfectionistPassRate=80, _ext_col_cache=None, _stream_colour_input=None,
        sensory_bus=None, _pixel_cpu=torch.zeros(3), _pixel_buf=torch.zeros(3))
    return obj


def test_sprite_web_and_chat_share_pixel(tutor):
    base = tutor.getPixelForStep(2)
    tutor.set_sprite_colour((5, 10, 15))
    bot = SimpleNamespace(tutor=tutor)
    adapter = WebAdapter(bot)
    adapter._init_web_state()
    assert (bot._web_R, bot._web_G, bot._web_B) == (5,10,15)
    client = adapter.app.test_client()
    assert client.post("/api/state", json={"R":256}).status_code == 400
    assert tutor._ext_col_cache == (5,10,15)
    assert client.post("/api/state", json={"B":255}).status_code == 200
    expected = .75 * base + .25 * torch.tensor([5.,10.,255.])/255
    for chat in (True, False):
        torch.testing.assert_close(tutor.getPixelForStep(2, chat=chat), expected)


@pytest.mark.parametrize("source",["discord","twitch","animation"])
def test_fading_colour(tutor, source):
    base = tutor.getPixelForStep(8)
    with patch("time.monotonic", return_value=10):
        tutor.set_stream_colour((255,0,0), source)
        assert tutor.stream_colour()["source"] == source
        for chat in (False, True):
            torch.testing.assert_close(tutor.getPixelForStep(8, chat=chat),
                                      .75*base + torch.tensor([.25,0.,0.]))
    with patch("time.monotonic", return_value=23):
        torch.testing.assert_close(tutor.getPixelForStep(8), base)


def test_only_fresh_voluntary_vision_colours_pixels(tutor, tmp_path):
    eye = Sight(tmp_path/"eye")
    tutor.sensory_bus = SimpleNamespace(sight=eye)
    cam = Mock(enabled=True)
    cam.read.return_value = np.full((32,32,3), [255,0,0], np.uint8)
    model = SimpleNamespace(cached_sensory=torch.ones(9))
    base = tutor.getPixelForStep(7)
    with patch("time.monotonic", return_value=100), patch("torch.bernoulli",
            side_effect=[torch.ones(1),torch.zeros(1)]):
        eye.observe(cam, model, (5,10,15), [0.]*7)
        assert eye.colour_shift() is not None
        changed = tutor.getPixelForStep(7)
        assert 0 < (changed-base).abs().max() <= .1
        torch.testing.assert_close(tutor.getPixelForStep(7, chat=True), changed)
    with patch("time.monotonic", return_value=161), patch("torch.bernoulli",return_value=torch.zeros(1)):
        assert eye.colour_shift() is None
        eye.observe(cam, model, (5,10,15), [0.]*7)
        torch.testing.assert_close(tutor.getPixelForStep(7), base)
    assert cam.read.call_count == 1


def test_bbycolour_reaches_tutor_with_web_offline(tutor, monkeypatch):
    import asyncio
    from unittest.mock import AsyncMock
    from phone.discord_bot import cog

    monkeypatch.setattr(cog, "data_manager", SimpleNamespace())
    bot = SimpleNamespace(tutor=tutor, babyName="bby", userMemory={}, _discord_reply=AsyncMock())
    controller = object.__new__(cog.babyBot_DISCORD_COG)
    controller.bot = bot
    controller._track_hidden_stat = Mock()
    controller._set_discord_bot_role_colour = AsyncMock(return_value=(False, "offline"))
    ctx = SimpleNamespace(author=SimpleNamespace(name="test"))
    asyncio.run(cog.babyBot_DISCORD_COG.bbycolour_command.callback.__wrapped__(
        controller, ctx, colour_input="#007bff"))
    assert tutor._ext_col_cache == (0, 123, 255)
    assert bot.userMemory["babyllm"]["colour"] == "#007bff"


@pytest.mark.parametrize("can_train, colour, expected", [
    (True, 0xFF007F, (255,0,127)), (False, 0xFF007F, None), (True, 0, None)])
def test_discord_role_tint_respects_training_consent(tutor, can_train, colour, expected):
    import asyncio
    from phone.discord_bot.bot import BABYBOT_DISCORD

    class Stop(Exception):
        pass

    bot = SimpleNamespace(check_year_boundary=Mock(), tutor=tutor, command_prefix="!",
        normalise_user_identity=str, has_explicit_opt_out=lambda _: False,
        temp_not_opt=set(), user=object(), can_user_retain=lambda *a, **k:True,
        can_user_train=lambda *a, **k:can_train, can_user_respond=lambda *a, **k:True,
        formatMessage=Mock(), _buffer_add=Mock(side_effect=Stop))
    message = SimpleNamespace(content="hi", clean_content="hi", mentions=[],
        channel=SimpleNamespace(id=123), author=SimpleNamespace(name="test",
        bot=False, colour=SimpleNamespace(value=colour)))
    with pytest.raises(Stop):
        asyncio.run(BABYBOT_DISCORD.on_message(bot, message))
    tint = tutor.stream_colour()
    assert (tint["rgb"] if tint else None) == expected
