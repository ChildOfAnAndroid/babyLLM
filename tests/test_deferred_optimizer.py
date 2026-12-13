from __future__ import annotations

from types import SimpleNamespace

import pytest

from babyLLM import BABYLLM


def test_deferred_optimizer_restores_only_at_training_barrier() -> None:
    loaded = []
    holder = SimpleNamespace(
        _deferred_optimizer_path="/tmp/baby.optim",
        _optimizer_load_error=None,
        _load_optimizer_state=lambda path: loaded.append(path),
    )

    assert BABYLLM.wait_for_optimizer_ready(holder) is True
    assert loaded == ["/tmp/baby.optim"]
    assert holder._deferred_optimizer_path is None


def test_deferred_optimizer_failure_blocks_training() -> None:
    def fail(_path):
        raise RuntimeError("corrupt optimizer")

    holder = SimpleNamespace(
        _deferred_optimizer_path="/tmp/baby.optim",
        _optimizer_load_error=None,
        _load_optimizer_state=fail,
    )

    with pytest.raises(RuntimeError, match="training is blocked"):
        BABYLLM.wait_for_optimizer_ready(holder)

    assert holder._deferred_optimizer_path is None
    assert isinstance(holder._optimizer_load_error, RuntimeError)


def test_optimizer_load_modes_are_mutually_exclusive() -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        BABYLLM.loadModel(
            SimpleNamespace(),
            async_optimizer=True,
            defer_optimizer=True,
        )


def test_bad_memory_does_not_clear_or_partially_overwrite_live_buffers():
    import torch
    def memory():
        return SimpleNamespace(shortTermMemory=torch.ones(2), longTermMemory=torch.ones(2))
    holder = SimpleNamespace(memory=memory(), memory2=memory())
    saved = {f"memory{i}_{kind}": torch.full((2,), 3.) for i in (1, 2) for kind in ("short", "long")}
    saved["memory2_long"][0] = float("nan")
    with pytest.raises(ValueError, match="memory2_long"):
        BABYLLM._restore_memory_buffers(holder, saved)
    for bank in (holder.memory, holder.memory2):
        for data in vars(bank).values():
            assert data.tolist() == [1., 1.]
    saved["memory2_long"][0] = 4.
    BABYLLM._restore_memory_buffers(holder, saved)
    assert holder.memory2.longTermMemory.tolist() == [4., 3.]
