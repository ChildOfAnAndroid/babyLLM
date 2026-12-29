from unittest.mock import Mock, patch
import pytest
import torch
from brain.LAYERS.sensory_bus import SensoryBus
from brain.LAYERS.music import Listening


@pytest.mark.parametrize("case", ["decline", "listen", "limit", "mute", "missing", "error"])
def test_control(tmp_path, case):
    bus = object.__new__(SensoryBus)
    audio = bus.audio = Mock()
    bus.audio_stream = None
    bus.has_audio = True
    bus._pyaudio = Mock()
    bus.audio_device_name = "mic"
    bus.audio_sample_rate = 48000
    bus.audio_frames_per_buffer = 4800
    bus.audio.get_device_count.return_value = 2
    bus.audio.get_device_info_by_index.side_effect = [
        dict(name="mic", maxInputChannels=0),
        dict(name="other" if case == "missing" else "mic", maxInputChannels=1),
    ].__getitem__
    stream = bus.audio.open.return_value
    stream.read.return_value = torch.randint(-2000,2000,(4800,),dtype=torch.int16).numpy().tobytes()
    ear = Listening(tmp_path / "test.ear")
    if case == "error":
        stream.read.side_effect = OSError
    bus.vision_bus = Mock()
    bus.ear = ear
    bus.end_lesson(live=True)
    bus.vision_bus.cleanup.assert_called_once()
    assert not ear.stop.is_set()
    bus.audio.terminate.assert_not_called()
    if case == "mute":
        ear.mute.touch()
    choices = [0] if case == "decline" else [1]*6 if case == "limit" else [1, 0]
    with patch("torch.bernoulli", side_effect=[torch.tensor([float(c)]) for c in choices]):
        ear.poll(bus, torch.ones(9), None)
        if case == "mute":
            assert ear.future is None
        elif case in ("error", "missing"):
            with pytest.raises(OSError):
                ear.future.result()
        else:
            ear.future.result()
            with patch("brain.LAYERS.music.time.monotonic", return_value=1e12):
                cue = ear.poll(bus, torch.ones(9), None)
            if case == "decline":
                assert ear.capture is None
            else:
                start, end = ear.capture
                assert start < end < 1e12
            cue.square().sum().add(cue.sum()).backward()
            ear.learn(cue)
            assert ear.switch_updates == 1
            assert ear.filter_updates == int(case != "decline")
            saved = torch.load(ear.path, weights_only=True)
            assert torch.equal(saved["net"]["switch.weight"], ear.net.switch.weight)
            assert saved["optim"]["state"]
    bus.cleanup()
    assert ear.stop.is_set()
    audio.terminate.assert_called_once()
    if case in ("listen", "limit", "error"):
        stream.close.assert_called_once()
        assert audio.open.call_args.kwargs["input_device_index"] == 1
        assert bus.audio_stream is None
    else:
        audio.open.assert_not_called()
    assert ear.seconds == {"listen": 2, "limit": 12}.get(case, 0)


def test_missing_ear_never_reset(tmp_path):
    path = tmp_path / "test.ear"
    Listening(path).close()
    path.unlink()
    with pytest.raises(FileNotFoundError):
        Listening(path)
    assert not path.exists()


def test_music_projection():
    from types import SimpleNamespace
    import torch
    from torch import nn
    from babyLLM import BABYLLM
    layer = nn.Sequential(nn.Linear(9, 32), nn.Tanh(), nn.Linear(32, 24))
    shell = SimpleNamespace(sensoryEmbed=layer)
    x = torch.ones(9)
    base = BABYLLM._embed_senses(shell, x)
    assert torch.equal(base, layer(x))
    outputs = []
    for cue in torch.eye(9):
        shell.cached_music = cue
        outputs.append(BABYLLM._embed_senses(shell, x) - base)
    assert torch.linalg.matrix_rank(torch.stack(outputs)) == 9
    outputs[0].sum().backward()
    assert layer[2].weight.grad.abs().sum() > 0
