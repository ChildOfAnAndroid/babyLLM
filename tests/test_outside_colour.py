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


@pytest.mark.parametrize("device", ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []))
def test_expression_feedback_is_delayed_shared_and_trainable(tutor, device):
    from babyLLM import BABYLLM
    from torch import nn
    tutor.device = device
    tutor._pixel_buf = torch.zeros(3, device=device)
    base = tutor.getPixelForStep(3).cpu()
    tutor.set_sprite_colour((0, 123, 255))
    tutor.predicted_stream_rgb = (40, 80, 120)
    lesson = tutor.getPixelForStep(3)
    torch.testing.assert_close(lesson.cpu(), .75*base + .25*torch.tensor([40.,80.,120.])/255)
    with patch("time.monotonic", return_value=10):
        tutor.set_stream_colour((200, 40, 80), "discord")
        chat = tutor.getPixelForStep(3, chat=True)
        torch.testing.assert_close(chat.cpu(), .75*base + .25*torch.tensor([80.,70.,110.])/255)
        assert chat.colour_observation == tuple(v/255 for v in
            (40,80,120,80,70,110,40,-10,-10,0,123,255))
        assert lesson.colour_observation[6:9] == (0,0,0)
        assert tutor.colour_expression()[2] == (40,-10,-10)
    with patch("time.monotonic", return_value=23):
        tutor.set_sprite_colour((10, 20, 30))
        other = tutor.getPixelForStep(3)
        torch.testing.assert_close(other, lesson)
        assert other.colour_observation != lesson.colour_observation
    layer = nn.Sequential(nn.Linear(9,512), nn.Tanh(), nn.Linear(512,16)).to(device)
    model = SimpleNamespace(sensoryEmbed=layer, cached_music=torch.ones(9,device=device,requires_grad=True))
    x = torch.zeros(9,device=device)
    diff = BABYLLM._embed_senses(model,x,chat) - BABYLLM._embed_senses(model,x)
    diff.sum().backward()
    torch.testing.assert_close(layer[2].weight.grad[0,128:140].cpu(),
                               .1*torch.tensor(chat.colour_observation),atol=1e-6,rtol=1e-5)


@pytest.mark.parametrize("sample", [False, True])
def test_token_weather_tracks_target_and_current_prediction(tutor, tmp_path, monkeypatch, sample):
    from contextlib import nullcontext
    from school.staffroom import tutor as module

    class EndProbe(Exception):
        pass

    monkeypatch.setattr(module, "babyStateFilePath", str(tmp_path / "state.json"))
    monkeypatch.setattr(module, "scheduledSampling", sample)
    monkeypatch.setattr(module, "trainingChunkSize", 3)
    rolling = []
    colours = []
    def forward(ids, **kwargs):
        rolling.append(kwargs["_arInputSeq"].tolist())
        if len(rolling) == 3:
            raise EndProbe
        return torch.zeros(3), torch.tensor(1)

    def compute(**kwargs):
        model.predPixel = torch.tensor([len(rolling) / 4, .5, .75])
        model.has_pixel_prediction = True
        return torch.tensor(1.)

    model = SimpleNamespace(optimizer=Mock(), prepare_stream_feedback=Mock(),
        forward_and_sample=forward, computeLoss=compute, predPixel=torch.zeros(3),
        pixelPupil=True, latestTokenEmbed=None, CEloss_used=1., AUXlossKL_used=0.,
        AUXlossCos_used=0., repLoss_used=0., pixelLoss_used=0., sensoryLoss_used=0.,
        take_stream_feedback_loss=lambda: None, cerebralLoad=0., dreamIntensity=0., memoryFlux=0.)
    vars(tutor).update(model=model, counsellor=SimpleNamespace(infodump=lambda _: nullcontext()),
        calligraphist=SimpleNamespace(S_renderTerminalText=str), numTokensPerStep=3,
        _token_buffer=torch.zeros(3,dtype=torch.long), totalTries=1, stream_feedback_reader=None,
        pixelNext=None, librarian=SimpleNamespace(indexToToken={1:"a"},tokenToIndex={}),
        char1=".",char2=".",char3=".",stats={},scheduledSamplingRate=1.,
        learningRateGOAL=.0005,perfectTokens=0,token_event_history=[],
        _build_token_event=lambda *args, **kwargs: colours.append(args[3]))
    with pytest.raises(EndProbe):
        tutor.trainStep([1,1,1], [2,1,2], 0.)
    assert rolling[1][-1] == (1 if sample else 2)
    assert tutor.tokenLevelCorrect == [0.,1.]
    assert colours == [(63,127,191),(127,127,191)]
    assert tutor.predicted_stream_rgb == colours[-1]
