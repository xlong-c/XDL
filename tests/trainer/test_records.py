"""RecordBus 与延迟物化测试."""

from __future__ import annotations

import time

import pytest
import torch

from xdl.callbacks.console_renderer import ConsoleRecordRenderer
from xdl.trainer.records import Record, RecordBus


def test_bus_batches_and_dispatches_in_order() -> None:
    bus = RecordBus(batch_size=8, window_s=0.02)
    seen: list[list[Record]] = []
    bus.subscribe(seen.append)
    bus.start()
    for i in range(20):
        bus.publish(Record(kind="train_step", tag="loss", value=float(i), step=i))
    bus.stop()
    flat = [r.step for batch in seen for r in batch]
    assert flat == list(range(20))
    assert bus.dispatched == 20
    assert all(len(batch) <= 8 for batch in seen[:-1])  # 末批为 stop flush, 可超窗


def test_bus_drops_unreliable_when_full() -> None:
    bus = RecordBus(maxsize=4, batch_size=64, window_s=5.0)
    received: list[Record] = []
    bus.subscribe(received.extend)
    for i in range(10):
        bus.publish(Record(kind="train_step", step=i))
    assert bus.dropped == 6
    bus.start()
    bus.stop()
    assert [r.step for r in received] == [0, 1, 2, 3]


def test_bus_reliable_not_dropped() -> None:
    bus = RecordBus(maxsize=4, batch_size=64, window_s=0.02)
    received: list[Record] = []
    bus.subscribe(received.extend)
    bus.start()
    for i in range(10):
        bus.publish(Record(kind="run_state", step=i, reliable=True))
    bus.stop()
    assert [r.step for r in received] == list(range(10))
    assert bus.dropped == 0


def test_bus_subscriber_failure_isolated() -> None:
    bus = RecordBus(batch_size=4, window_s=0.02)
    good: list[Record] = []

    def bad(batch: list[Record]) -> None:
        raise RuntimeError("consumer down")

    bus.subscribe(bad)
    bus.subscribe(good.extend)
    bus.start()
    bus.publish(Record(kind="train_step", step=1))
    bus.stop()
    assert [r.step for r in good] == [1]


def test_materialize_single_gpu_sync(monkeypatch) -> None:
    from xdl.trainer.core_model import CoreModel

    calls = {"stack": 0}
    real_stack = torch.stack

    def counting_stack(*args, **kwargs):
        calls["stack"] += 1
        return real_stack(*args, **kwargs)

    monkeypatch.setattr(torch, "stack", counting_stack)

    class Bare(CoreModel):
        def __init__(self) -> None:
            self._step_metrics = _FakeStore()
            self.record_bus = RecordBus()
            self._pending_tensor_logs = []
            self._pending_scalar_logs = []
            self.record_phase = "train"
            self.trainer = None

    class _FakeStore:
        def __init__(self) -> None:
            self.values: dict[str, float] = {}

        def log(self, name: str, value: float) -> None:
            self.values[name] = value

    model = Bare()
    published: list[Record] = []
    model.record_bus.subscribe(published.extend)
    model.log("loss", torch.tensor(0.5), prefix="train")
    model.log("acc", torch.tensor(0.9), prefix="train")
    model.log("lr", 1e-3)
    assert calls["stack"] == 0  # log 不同步
    model.materialize_logs()
    model.record_bus.start()
    model.record_bus.stop()
    assert calls["stack"] == 1  # 一次物化
    assert model._step_metrics.values == {
        "train_loss": pytest.approx(0.5),
        "train_acc": pytest.approx(0.9),
        "lr": pytest.approx(1e-3),
    }
    assert {r.tag for r in published} == {"train_loss", "train_acc", "lr"}
    model.materialize_logs()
    assert calls["stack"] == 1  # 空 pending 不再 sync


def test_console_renderer_rate_limits(capsys) -> None:
    renderer = ConsoleRecordRenderer(log_frequency=10, min_interval_s=0.0)
    renderer([Record(kind="train_step", tag="train_loss", value=0.5, step=5)])
    renderer([Record(kind="train_step", tag="train_loss", value=0.4, step=10)])
    renderer(
        [Record(kind="val_epoch", epoch=2, payload={"metrics": {"val_loss": 0.3}})]
    )
    out = capsys.readouterr().out
    assert "step 5" not in out
    assert "step 10" in out
    assert "val epoch 2" in out
    assert "val_loss 0.3000" in out


def test_bus_window_flush_latency() -> None:
    bus = RecordBus(batch_size=1024, window_s=0.05)
    seen: list[float] = []
    bus.subscribe(lambda batch: seen.append(time.monotonic()))
    bus.start()
    start = time.monotonic()
    bus.publish(Record(kind="train_step", step=1))
    bus.stop()
    assert seen and seen[0] - start < 0.5
