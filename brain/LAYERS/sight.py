"""Short, voluntary RGB glimpses and internal context, trained by the lesson."""
import os
import time
import torch
from torch import nn
from brain.LAYERS.music import SenseLearner


class Retina(nn.Module):
    def __init__(self):
        super().__init__()
        self.filters = nn.Sequential(
            nn.Conv2d(3, 12, 5, 2, 2), nn.GELU(),
            nn.Conv2d(12, 16, 3, 2, 1), nn.GELU(),
            nn.AdaptiveAvgPool2d(4), nn.Flatten(), nn.Linear(256, 32))
        self.context = nn.Linear(9 + 9 + 3 + 7, 32)
        self.attend = nn.Linear(32, 7)
        self.body = nn.Linear(7, 32, bias=False)
        self.memory = nn.GRUCell(32, 32)
        self.switch = nn.Linear(32, 1)
        self.out = nn.Linear(32, 12)


class Sight(SenseLearner):
    def __init__(self, path):
        super().__init__(path, Retina())
        self.mute = self.path.with_name("camera.off")
        self.next_check = 0.
        self.capture = None
        self.frames = 0
        self.previous = torch.zeros(32)
        self._colour_change = None

    def colour_shift(self):
        sample = self._colour_change
        if sample is None or self.status != "finished":
            return None
        change, when = sample
        remaining = max(0., 1. - (time.monotonic() - when) / 60.)
        return tuple(.05 * remaining * c for c in change) if remaining else None

    def observe(self, camera, model, rgb, body):
        self.capture = None
        sensory = model.cached_sensory
        sound = getattr(model, "cached_music", None)
        colour = torch.tensor(rgb if rgb is not None else (128,)*3, dtype=torch.float32) / 255
        values = torch.tensor(body, dtype=torch.float32)
        context = torch.cat((sensory.detach().cpu(), sound.cpu() if sound is not None
                             else torch.zeros(9), colour, values))
        state = self.net.context(context).tanh()
        state = self.net.memory(state + self.net.body(values * self.net.attend(state).sigmoid()),
                                self.previous)
        decisions = []
        if self.mute.exists() or not camera.enabled:
            self.status = "disabled"
        elif time.monotonic() >= self.next_check:
            self.frames = 0
            self._colour_change = None
            before = state
            self.status = "declined"
            try:
                for _ in range(4):
                    probability = self.net.switch(state).sigmoid()
                    action = torch.bernoulli(probability.detach())
                    gate = action + (probability - probability.detach())
                    decisions.append(gate)
                    if not action.item() or self.mute.exists():
                        break
                    frame = camera.read()
                    if frame is None:
                        self.status = "unavailable"
                        break
                    when = time.monotonic()
                    self.capture = (self.capture[0] if self.capture else when, when)
                    pixels = torch.from_numpy(frame).permute(2, 0, 1).float().unsqueeze(0) / 255
                    seen = self.net.memory(self.net.filters(pixels)[0], state)
                    state = state + gate * (seen - state)
                    self.frames += 1
                    self.status = "finished"
                if self.frames and self.status == "finished":
                    # Isolate the learned response to frames from the pre-glimpse
                    # context. Keep the target colour free of an old lesson graph.
                    with torch.no_grad():
                        delta = self.net.out(state).tanh()[:3] - self.net.out(before).tanh()[:3]
                        if delta.isfinite().all():
                            self._colour_change = (delta.tolist(), time.monotonic())
            finally:
                camera.cleanup()
                self.next_check = time.monotonic() + (15 if self.status == "declined" else 60)
        self.previous = state.detach()
        action = torch.stack(decisions).mean(0) if decisions else torch.zeros(1)
        self.pending = torch.cat((self.net.out(state).tanh(), action))
        return self.pending.detach().to(sensory.device).requires_grad_()


class VisionBus:
    def __init__(self, index, size, backend, skip):
        self.index, self.size, self.backend = index, size, backend
        self.camera = None
        self.enabled = (index is not None and index not in (skip or [])
                        and os.getenv("BBY_VISION_DISABLE", "").lower() not in {"1","true","yes"})

    def read(self):
        if not self.enabled:
            return None
        import cv2
        if self.camera is None:
            backend = self.backend or cv2.CAP_ANY
            if isinstance(backend, str):
                backend = getattr(cv2, "CAP_" + backend.upper().removeprefix("CAP_"))
            self.camera = cv2.VideoCapture(self.index, backend)
        ok, frame = self.camera.read()
        if not ok or frame is None:
            return None
        small = cv2.resize(frame, (self.size, self.size), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

    def cleanup(self):
        if self.camera is not None:
            self.camera.release()
            self.camera = None


def thermal_state():
    """macOS thermal pressure, separate from temperature in degrees."""
    import sys
    if sys.platform != "darwin":
        return None
    import ctypes as ct
    try:
        lib = ct.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
        objc = ct.CDLL("/usr/lib/libobjc.A.dylib")
        ptr = ct.c_void_p
        objc.objc_getClass.restype = objc.sel_registerName.restype = ptr
        send = ct.CFUNCTYPE(ptr, ptr, ptr)(("objc_msgSend", objc))
        read = ct.CFUNCTYPE(ct.c_long, ptr, ptr)(("objc_msgSend", objc))
        obj = send(objc.objc_getClass(b"NSProcessInfo"), objc.sel_registerName(b"processInfo"))
        if obj:
            value = read(obj, objc.sel_registerName(b"thermalState"))
            return value if value in range(4) else None
    except (OSError, AttributeError):
        pass
    return None
