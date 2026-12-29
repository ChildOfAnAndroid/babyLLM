# CHARIS CAT 2025
# --- ʕっʘ‿ʘʔっ ---
# BABYLLM // phone/discord_bot/autonomy.py
# v1.1

import json
import os
import time


class AutonomyPlanner:
    """Observe idle opportunities without authoring dialogue or extra lessons.

    The normal idle worker owns lesson selection and training consent. Keep
    previous planner settings/history on disk untouched, including on startup.
    """

    def __init__(self, bot, state_path: str | None = None):
        self.bot = bot
        self.state_path = state_path or os.path.join(os.path.dirname(__file__), "autonomy.json")
        self.state = {}
        self.last_observation = None
        try:
            with open(self.state_path, encoding="utf-8") as f:
                settings = json.load(f)
            if isinstance(settings, dict):
                self.state = settings
        except (OSError, ValueError):
            pass

    @property
    def enabled(self) -> bool:
        return bool(self.state.get("enabled", True))

    async def maybe_act(self):
        if not self.enabled:
            return
        try:
            interval = float(self.state.get("min_interval_sec", 420))
            last = float(self.state.get("last_tick", 0))
        except (TypeError, ValueError):
            interval, last = 420, 0
        now = time.time()
        if now - last < (interval if interval >= 300 else 420):
            return
        self.state["last_tick"] = now
        self.last_observation = self._read_signals()

    def _read_signals(self):
        """Collect gentle heuristics from the live model and buffers.

        Returns a dict with safe defaults so decisions remain robust.
        """
        out = {
            "attn_gate": None,
            "mem_flux": None,
            "cerebral": None,
            "stability": None,
            "queue_len": 0,
            "buffer_len": 0,
        }
        try:
            out["queue_len"] = (
                self.bot.training_queue.qsize()
                if hasattr(self.bot, "training_queue")
                else 0
            )
        except Exception:
            out["queue_len"] = 0
        try:
            out["buffer_len"] = len(self.bot.buffer)
        except Exception:
            out["buffer_len"] = 0

        # model vitals
        try:
            mdl = self.bot.babyLLM
            out["mem_flux"] = float(getattr(mdl, "memoryFlux", 0.0) or 0.0)
            out["cerebral"] = float(getattr(mdl, "cerebralLoad", 0.0) or 0.0)
            out["stability"] = float(getattr(mdl, "learningStability", 0.0) or 0.0)
        except Exception:
            pass

        # attention gate scale, if available
        try:
            attn = getattr(self.bot.babyLLM, "attention", None)
            if attn and hasattr(attn, "getAttentionStats"):
                stats = attn.getAttentionStats() or {}
                gate = stats.get("2A_gateScale")
                if gate is None:
                    gate = stats.get("2A_gate_scale")
                if gate is not None:
                    out["attn_gate"] = float(gate)
        except Exception:
            pass
        return out
