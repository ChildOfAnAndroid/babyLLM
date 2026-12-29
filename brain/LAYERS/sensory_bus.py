import math
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path
from shutil import which

import torch
from brain.LAYERS.sight import Sight, VisionBus, thermal_state


class SensoryBus:
    """Samples environment and maintains slow-moving sensory state."""

    def __init__(
        self,
        *,
        vision_device_index=None,
        vision_backend=None,
        vision_skip_indices=None,
        vision_downsample: int = 32,
        audio_device_name=None,
        audio_sample_rate: int = 44100,
        audio_frames_per_buffer: int = 1024,
        ear_path=None,
        temp_step_interval: int = 1,
    ):
        self.t = 0
        self.stream_sample = None
        self.audio_device_name = audio_device_name
        self.audio_sample_rate = int(audio_sample_rate)
        self.audio_frames_per_buffer = int(audio_frames_per_buffer)
        self.temp_step_interval = max(1, int(temp_step_interval))

        self.ema = {
            "global_light": 0.5,
            "global_motion": 0.0,
            "left_right_bias": 0.0,
            "top_bottom_bias": 0.0,
            "contrast_intrusion": 0.0,
            "noise": 0.3,
            "time_of_day": 0.0,
            "interaction_recency": 0.0,
            "training_age": 0.0,
            "device_temp_c": 40.0,
        }

        neutral = 0.5
        self.state = {
            "global_light_delta": neutral,
            "global_motion_delta": neutral,
            "left_right_bias_delta": neutral,
            "top_bottom_bias_delta": neutral,
            "contrast_intrusion_delta": neutral,
            "noise_delta": neutral,
            "time_of_day_delta": neutral,
            "interaction_recency_delta": neutral,
            "training_age_delta": neutral,
            "device_temp_c_delta": neutral,
        }

        self.last_heard = self.last_seen = self.last_sample = None
        self.last_interaction_time = time.time()
        self._ema_initialized = False
        self._last_temp_c = None

        self.vision_bus = VisionBus(vision_device_index, vision_downsample,
                                    vision_backend, vision_skip_indices)
        self.sight = None
        self.thermal = None
        if ear_path:
            try:
                self.sight = Sight(Path(ear_path).with_suffix(".sight"))
            except Exception as exc:
                print("[sight] preserving existing state:", exc)

        self.has_audio = False
        self._pyaudio = None
        self.audio = None
        self.audio_stream = None
        self.ear = None
        self.audio_status = "disabled"
        self._osx_cpu_temp_available = None

        if self.audio_device_name and ear_path:
            try:
                import pyaudio
                self._pyaudio = pyaudio
                self.audio = pyaudio.PyAudio()
                self.has_audio = True
                from brain.LAYERS.music import Listening
                self.ear = Listening(ear_path)
                self.audio_status = "ready"
            except Exception as exc:
                print("[ear] unavailable, preserving existing state:", exc)
                self.audio_status = "unavailable"

    def mark_interaction(self):
        self.last_interaction_time = time.time()

    def step(self, total_turns: int):
        self.t += 1

        now = datetime.now()
        time_of_day = (
            now.hour
            + (now.minute / 60.0)
            + (now.second / 3600.0)
            + (now.microsecond / 3_600_000_000.0)
        ) / 24.0

        dt = time.time() - self.last_interaction_time
        interaction_recency = math.exp(-dt / 120.0)

        if total_turns < 1:
            training_age = 0.0
        else:
            training_age = math.log10(total_turns + 1) / 5.0

        raw_noise = getattr(self, "auditory_response", 0.3)
        if self.t == 1 or self.t % self.temp_step_interval == 0:
            self._last_temp_c = self._sample_temperature_c()
            self.thermal = thermal_state()
        raw_temp_c = self._last_temp_c
        self.body = (time_of_day, max(dt, 0.) / 3600, total_turns / 1e6,
                     (raw_temp_c or 0.) / 100, float(raw_temp_c is not None),
                     (self.thermal or 0) / 3, float(self.thermal is not None))
        # Old grayscale summary slots stay neutral for checkpoint compatibility.
        raw_values = {
            "noise": self._safe_value(
                raw_noise, self.ema["noise"], min_val=0.0, max_val=1.0
            ),
            "time_of_day": self._safe_value(
                time_of_day, self.ema["time_of_day"], min_val=0.0, max_val=1.0
            ),
            "interaction_recency": self._safe_value(
                interaction_recency,
                self.ema["interaction_recency"],
                min_val=0.0,
                max_val=1.0,
            ),
            "training_age": self._safe_value(
                training_age, self.ema["training_age"], min_val=0.0, max_val=1.0
            ),
            "device_temp_c": self._safe_value(
                raw_temp_c, self.ema["device_temp_c"], min_val=-10.0, max_val=120.0
            ),
        }

        if raw_temp_c is None:
            raw_values.pop("device_temp_c")
            self.state["device_temp_c_delta"] = 0.5
        if not self._ema_initialized:
            for key, raw in raw_values.items():
                self.ema[key] = raw
            neutral = 0.5
            self.state["global_light_delta"] = neutral
            self.state["global_motion_delta"] = neutral
            self.state["left_right_bias_delta"] = neutral
            self.state["top_bottom_bias_delta"] = neutral
            self.state["contrast_intrusion_delta"] = neutral
            self.state["noise_delta"] = neutral
            self.state["time_of_day_delta"] = neutral
            self.state["interaction_recency_delta"] = neutral
            self.state["training_age_delta"] = neutral
            self.state["device_temp_c_delta"] = neutral
            self._ema_initialized = True
            self.stream_sample = {"at": time.time(), "deltas": dict(self.state)}
            return

        K = {
            "global_light": 3.0,
            "global_motion": 4.0,
            "left_right_bias": 3.0,
            "top_bottom_bias": 3.0,
            "contrast_intrusion": 3.0,
            "noise": 3.0,
            "time_of_day": 2.0,
            "interaction_recency": 4.0,
            "training_age": 2.0,
            "device_temp_c": 1.5,
        }
        ema_alpha = {
            "global_motion": 0.9,
            "left_right_bias": 0.9,
            "top_bottom_bias": 0.9,
            "contrast_intrusion": 0.9,
            "noise": 0.9,
            "time_of_day": 0.999,  # Keep slow (it IS slow)
            "interaction_recency": 0.9,
        }

        delta_keys = {
            "global_light": "global_light_delta",
            "global_motion": "global_motion_delta",
            "left_right_bias": "left_right_bias_delta",
            "top_bottom_bias": "top_bottom_bias_delta",
            "contrast_intrusion": "contrast_intrusion_delta",
            "noise": "noise_delta",
            "time_of_day": "time_of_day_delta",
            "interaction_recency": "interaction_recency_delta",
            "training_age": "training_age_delta",
            "device_temp_c": "device_temp_c_delta",
        }

        for key, raw in raw_values.items():
            prev = self.ema[key]
            alpha = ema_alpha.get(key, 0.99)
            self.ema[key] = (alpha * prev) + ((1.0 - alpha) * raw)

            k_base = K.get(key, 2.0)
            prior = self._safe_value(
                self.state.get(delta_keys.get(key, ""), 0.5),
                0.5,
                min_val=0.0,
                max_val=1.0,
            )
            delta_hint = abs(prior - 0.5) * 2.0
            k = (k_base * 0.9) + (delta_hint * 0.1)
            delta_raw = raw - self.ema[key]
            if key == "time_of_day":
                delta_raw = (delta_raw + 0.5) % 1.0 - 0.5
            delta = math.tanh(delta_raw * k)
            delta_pos = (delta + 1.0) * 0.5

            delta_key = delta_keys.get(key)
            if delta_key is not None:
                self.state[delta_key] = delta_pos
        self.stream_sample = {"at": time.time(), "deltas": dict(self.state)}

    def get_tensor(self, device):
        return torch.tensor(
            [
                self.state["global_light_delta"],
                self.state["noise_delta"],
                self.state["time_of_day_delta"],
                self.state["interaction_recency_delta"],
                self.state["training_age_delta"],
                self.state["global_motion_delta"],
                self.state["left_right_bias_delta"],
                self.state["top_bottom_bias_delta"],
                self.state["contrast_intrusion_delta"],
            ],
            device=device,
            dtype=torch.float32,
        )

    def get_device_temp_c_tensor(self, device):
        return torch.tensor(
            self.state["device_temp_c_delta"], device=device, dtype=torch.float32
        )



    def end_lesson(self, *, live):
        # A unified worker reuses this tutor across many short lessons.
        if not live:
            self.cleanup()
        elif self.vision_bus is not None:
            self.vision_bus.cleanup()

    def cleanup(self):
        if self.vision_bus is not None:
            self.vision_bus.cleanup()
        if self.ear is not None:
            self.ear.close()
        self._close_audio_stream()
        if self.audio is not None:
            try:
                self.audio.terminate()
            except Exception:
                pass
            self.audio = None

    def _safe_value(self, value, fallback, *, min_val=None, max_val=None) -> float:
        try:
            if value is None or not math.isfinite(value):
                value = fallback
            value = float(value)
        except Exception:
            value = float(fallback)
        if min_val is not None:
            value = max(min_val, value)
        if max_val is not None:
            value = min(max_val, value)
        return value

    def update_senses(self, model, rgb):
        self.update_ear(model, rgb)
        model.cached_sight = None
        if self.sight is not None and self.sight.status != "paused":
            try:
                model.cached_sight = self.sight.observe(self.vision_bus, model, rgb, self.body)
            except Exception as exc:
                self.sight.pending = None
                self.sight.status = "unavailable"
                print("[sight] skipped:", exc)

        heard = self.ear.capture if self.ear is not None and self.ear.pending is not None else None
        seen = self.sight.capture if model.cached_sight is not None else None
        model.cached_timing = self.sample_timing(heard, seen, time.monotonic(), model.cached_sensory)

    def sample_timing(self, heard, seen, now, ref):
        # Times belong to completed observations, never a worker still recording.
        # A cached cue or a decision to stay closed doesn't refresh its timestamp.
        previous, self.last_sample = self.last_sample, now
        self.last_heard = heard or self.last_heard
        self.last_seen = seen or self.last_seen
        audio, image = self.last_heard, self.last_seen
        if audio is None and image is None:
            return None

        if heard or seen:
            def age(interval):
                return f"{now - interval[1]:.3f}s" if interval else "none"
            print(f"[sense timing] audio age={age(audio)} vision age={age(image)} "
                  f"new audio={bool(heard)} new vision={bool(seen)}")

        def seconds(t):
            return math.asinh(t) / 10

        def describe(interval, fresh):
            if interval is None:
                return (0.,) * 4
            start, end = interval
            return (1., float(fresh is not None), seconds(now - end), seconds(end - start))

        gap = seconds(audio[1] - image[1]) if audio and image else 0.
        elapsed = seconds(now - previous) if previous is not None else 0.
        return ref.new_tensor((*describe(audio, heard), *describe(image, seen), gap, elapsed))

    def learn_senses(self, model):
        # Add the visual route to the fresh sound leaf before the ear
        # consumes its accumulated gradient. Older cues are detached in update_ear.
        if self.sight is not None and self.sight.pending is not None:
            try:
                self.sight.learn(model.cached_sight)
            except Exception as exc:
                self.sight.status = "paused"
                print("[sight] paused to preserve state:", exc)

        self.learn_ear(model)

    def open_mic(self):
        inputs = [i for i in range(self.audio.get_device_count())
                  if self.audio.get_device_info_by_index(i)["name"] == self.audio_device_name
                  and self.audio.get_device_info_by_index(i)["maxInputChannels"] > 0]
        if len(inputs) != 1 or not self.has_audio:
            raise OSError("No unique microphone")
        self.audio_stream = self.audio.open(
            format=self._pyaudio.paInt16, channels=1, rate=self.audio_sample_rate,
            input=True, input_device_index=inputs[0], frames_per_buffer=self.audio_frames_per_buffer)

    def update_ear(self, model, rgb):
        if self.ear is None:
            return
        try:
            cue = self.ear.poll(self, model.cached_sensory, rgb)
            if cue is not None:
                model.cached_music = cue
                self.auditory_response = .3 + .25 * self.ear.pending[0].detach().item()
            elif self.ear.mute.exists():
                model.cached_music = None
                self.auditory_response = .3
            elif model.cached_music is not None:
                model.cached_music = model.cached_music.detach()
        except Exception as exc:
            self.ear.status = "unavailable"
            model.cached_music = None
            print("[ear] skipped:", exc)

    def learn_ear(self, model):
        if self.ear is not None and self.ear.pending is not None:
            try:
                self.ear.learn(model.cached_music)
            except Exception as exc:
                print("[ear] paused to preserve state:", exc)
                self.ear.status = "paused"
                self.ear.next_check = float("inf")

    def _close_audio_stream(self):
        if self.audio_stream is not None:
            try:
                self.audio_stream.close()
                self.audio_stream = None
            except Exception:
                self.audio_status = "close_failed"
                self.has_audio = False

    def _sample_temperature_c(self):
        try:
            import psutil

            temps = psutil.sensors_temperatures()
            if not temps:
                return self._sample_temperature_osx()
            readings = []
            for entries in temps.values():
                for entry in entries:
                    if entry.current is not None:
                        readings.append(entry.current)
            if not readings:
                return self._sample_temperature_osx()
            avg_c = sum(readings) / len(readings)
            if avg_c < -10.0 or avg_c > 120.0:
                return self._sample_temperature_osx()
            return float(avg_c)
        except Exception:
            return self._sample_temperature_osx()

    def _sample_temperature_osx(self):
        if self._osx_cpu_temp_available is None:
            self._osx_cpu_temp_available = which("osx-cpu-temp") is not None
        if not self._osx_cpu_temp_available:
            return self._sample_temperature_ioreg()
        try:
            result = subprocess.run(
                ["osx-cpu-temp"],
                capture_output=True,
                text=True,
                timeout=0.5,
                check=False,
            )
            text = result.stdout.strip() or result.stderr.strip()
            match = re.search(r"([0-9]+(?:\.[0-9]+)?)", text)
            if match:
                temp_c = float(match.group(1))
                if 0.0 < temp_c <= 120.0:
                    return temp_c
        except Exception:
            return self._sample_temperature_ioreg()
        return self._sample_temperature_ioreg()

    def _sample_temperature_ioreg(self):
        try:
            result = subprocess.run(
                ["ioreg", "-r", "-n", "AppleSmartBattery", "-k", "Temperature"],
                capture_output=True,
                text=True,
                timeout=0.5,
                check=False,
            )
            text = result.stdout + result.stderr
            match = re.search(r"\"Temperature\"\s*=\s*(\d+)", text)
            if match:
                raw = int(match.group(1))
                temp_c = raw / 100.0
                if 0.0 < temp_c <= 120.0:
                    return float(temp_c)
        except Exception:
            return None
        return None
