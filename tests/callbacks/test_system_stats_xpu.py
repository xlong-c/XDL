"""XPU memory reporting in SystemStatsCallback."""

import types

import pytest
import torch

from xdl.callbacks import SystemStatsCallback


def test_system_stats_reports_xpu_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    messages: list[str] = []

    class FakeLogger:
        @staticmethod
        def info(message: str) -> None:
            messages.append(message)

    fake_xpu = types.SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 1,
        memory_allocated=lambda index: 2 * 1024**3 if index == 0 else 0,
    )
    monkeypatch.setattr("xdl.callbacks.logging_callback.logger", FakeLogger())
    monkeypatch.setattr(torch, "xpu", fake_xpu)
    trainer = types.SimpleNamespace(global_step=0, device=torch.device("xpu"))

    callback = SystemStatsCallback(log_frequency=1)
    callback.on_train_batch_end(trainer, None, {}, {}, 0)

    assert any("gpu0_mem_gb: 2.00" in message for message in messages)
