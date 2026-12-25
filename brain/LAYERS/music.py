"""Trainable waveform input. Only the ordinary lesson supplies a gradient."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import threading
import time

import torch
from torch import nn

from brain.optimizer import SophiaG


class Ear(nn.Module):
    def __init__(self):
        super().__init__()
        self.filters = nn.Sequential(
            nn.Conv1d(1, 24, 192, stride=24), nn.GELU(),
            nn.Conv1d(24, 24, 40, stride=20), nn.GELU())
        self.context = nn.Linear(12, 24)
        self.memory = nn.GRU(24, 24, batch_first=True)
        self.switch = nn.Linear(24, 1)
        self.out = nn.Linear(24, 8)

    def hear(self, pcm, state):
        wave = torch.frombuffer(pcm, dtype=torch.int16).float() / 32768.
        frames = self.filters(wave.view(1, 1, -1)).transpose(1, 2)
        _, state = self.memory(frames, state)
        return state

    def choose(self, state):
        probability = self.switch(state.flatten()).sigmoid()
        action = torch.bernoulli(probability.detach())
        # Straight-through surrogate. No target for either action.
        return bool(action.item()), action + (probability - probability.detach())


class SenseLearner:
    def __init__(self, path, net):
        self.path = Path(path)
        self.net = net.cpu()
        self.optim = SophiaG(self.net.parameters(), lr=.0003, betas=(.9, .999), weight_decay=0.)
        self.updates = self.filter_updates = self.switch_updates = 0
        self.status = "ready"
        self.pending = None
        marker = Path(str(self.path) + ".created")
        if self.path.exists() or marker.exists():
            saved = torch.load(self.path, map_location="cpu", weights_only=True)
            self.net.load_state_dict(saved["net"], strict=True)
            # Adam and SophiaG both accumulate raw squared gradients.
            # Keep the existing betas, counters and tensors, including inactive filters.
            optim = saved["optim"]
            for state in optim["state"].values():
                if "exp_avg_sq" in state:
                    state["hessian"] = state.pop("exp_avg_sq")
            self.optim.load_state_dict(optim)
            for name, value in self.net.state_dict().items():
                original = saved["net"][name]
                if value.dtype != original.dtype or not torch.equal(value, original):
                    raise RuntimeError(f"Failed to preserve {self.path.suffix} parameter {name}")
            print(f"[{self.path.suffix}] SophiaG restored, {len(saved['net'])} tensors verified")
            self.updates, self.filter_updates, self.switch_updates = saved["counts"]
        else:
            self.save()
        marker.touch(exist_ok=True)

    def save(self):
        temp = Path(str(self.path) + ".tmp")
        torch.save(dict(net=self.net.state_dict(), optim=self.optim.state_dict(),
                        optimizer=type(self.optim).__name__,
                        counts=(self.updates, self.filter_updates, self.switch_updates)), temp)
        os.replace(temp, self.path)

    def learn(self, leaf):
        pending, self.pending = self.pending, None
        if pending is None or leaf is None or leaf.grad is None:
            return
        grad = leaf.grad.detach().cpu()
        if not torch.isfinite(grad).all() or not grad.any():
            return
        self.optim.zero_grad(set_to_none=True)
        pending.backward(grad)
        nn.utils.clip_grad_norm_(self.net.parameters(), 1., error_if_nonfinite=True)
        def reached(layer):
            return int(layer.weight.grad is not None and layer.weight.grad.any().item())
        self.filter_updates += reached(self.net.filters[0])
        self.switch_updates += reached(self.net.switch)
        self.optim.step()
        self.updates += 1
        self.save()


class Listening(SenseLearner):
    def __init__(self, path):
        super().__init__(path, Ear())
        self.mute = self.path.with_name("microphone.off")
        self.seconds = 0
        self.stop = threading.Event()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="bby-ear")
        self.future = self.pending = None
        self.capture = None
        self.next_check = 0.

    def observe(self, bus, context):
        state = self.net.context(context).tanh().view(1, 1, -1)
        decisions = []
        start = end = None
        self.seconds = 0
        try:
            for _ in range(6):
                if self.stop.is_set() or self.mute.exists():
                    self.status = "muted"
                    return None
                listen, gate = self.net.choose(state)
                decisions.append(gate)
                if not listen:
                    break
                if bus.audio_stream is None:
                    bus.open_mic()
                self.status = "listening"
                pcm = bytearray()
                for _ in range(20):
                    if self.stop.is_set() or self.mute.exists():
                        self.status = "muted"
                        return None
                    block = bus.audio_stream.read(bus.audio_frames_per_buffer, exception_on_overflow=False)
                    if len(block) != bus.audio_frames_per_buffer * 2:
                        raise OSError("Incomplete audio")
                    end = time.monotonic()
                    if start is None:
                        start = end - bus.audio_frames_per_buffer / bus.audio_sample_rate
                    pcm.extend(block)
                heard = self.net.hear(pcm, state)
                state = state + gate * (heard - state)
                self.seconds += 2
            self.status = "finished" if self.seconds else "declined"
            # The action is itself perceivable, even when he leaves the mic off.
            signal = self.net.out(state.flatten()).tanh() * decisions[0]
            interval = (start, end) if start is not None else None
            return torch.cat((signal, torch.stack(decisions).mean(0))), interval
        finally:
            bus._close_audio_stream()

    def poll(self, bus, sensory, rgb):
        self.pending = None
        if self.future is not None:
            if not self.future.done():
                return None
            future, self.future = self.future, None
            self.next_check = time.monotonic() + (60 if self.seconds else 15)
            result = future.result()
            if result is not None and not self.mute.exists():
                self.pending, self.capture = result
                return self.pending.detach().to(sensory.device).requires_grad_()
        elif time.monotonic() >= self.next_check and not self.mute.exists():
            colour = torch.tensor(rgb if rgb is not None else (128,)*3, dtype=torch.float32) / 255
            context = torch.cat((sensory.detach().cpu(), colour))
            self.future = self.pool.submit(self.observe, bus, context)
        return None

    def close(self):
        self.stop.set()
        self.pool.shutdown(wait=True, cancel_futures=True)
