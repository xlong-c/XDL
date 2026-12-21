"""DashboardCallback event payload tests."""

from __future__ import annotations

from typing import Any, Dict

from xdl.callbacks import DashboardCallback
from xdl.trainer.records import Record


class FakeTrainer:
    current_epoch = 3
    global_step = 7
    total_train_steps = 96
    should_stop = False
    control = None


class FakeModel:
    current_metrics = {"train_loss": 0.25, "lr": 1e-3, "ignored": "text"}
    last_epoch_avg = {"train_loss": 0.4, "val_accuracy": 0.9}


def test_callback_emits_scalar_metrics_and_reliable_lifecycle_events() -> None:
    events: list[tuple[str, Dict[str, Any], bool]] = []
    callback = DashboardCallback(
        lambda event_type, payload, reliable: events.append(
            (event_type, payload, reliable)
        ),
        every_n_steps=2,
        interval_s=0.0,
    )
    trainer = FakeTrainer()
    model = FakeModel()

    callback.on_train_start(trainer, model)
    # 消费者模型: train_step 记录按 step 聚合, every_n_steps=2 过滤奇数步.
    callback._consume(
        [
            Record(kind="train_step", tag="train_loss", value=0.25, step=7, epoch=3),
            Record(kind="train_step", tag="lr", value=1e-3, step=7, epoch=3),
        ]
    )
    trainer.global_step = 8
    callback._consume(
        [
            Record(kind="train_step", tag="train_loss", value=0.25, step=8, epoch=3),
            Record(kind="train_step", tag="lr", value=1e-3, step=8, epoch=3),
            Record(kind="train_step", tag="ignored", value=None, step=8, epoch=3),
        ]
    )
    callback.on_train_epoch_end(trainer, model)

    assert [event[0] for event in events] == [
        "run_state",
        "metrics",
        "train_epoch_end",
    ]
    assert events[0][1] == {
        "state": "running",
        "epoch": 3,
        "global_step": 7,
        "total_train_steps": 96,
    }
    metric_event = events[1]
    assert metric_event[1]["global_step"] == 8
    assert metric_event[1]["metrics"] == {"train_loss": 0.25, "lr": 1e-3}
    assert metric_event[2] is False
    assert events[0][2] is True


def test_callback_disables_broken_sink_without_raising() -> None:
    attempts = 0

    def broken_sink(event_type: str, payload: Dict[str, Any], reliable: bool) -> None:
        nonlocal attempts
        del event_type, payload, reliable
        attempts += 1
        raise OSError("event queue is closed")

    callback = DashboardCallback(broken_sink)
    callback.on_fit_start(FakeTrainer(), FakeModel())
    callback.on_train_start(FakeTrainer(), FakeModel())

    assert attempts == 1


def test_first_bad_loss_survives_step_sampling_once() -> None:
    events: list[tuple[str, Dict[str, Any], bool]] = []
    callback = DashboardCallback(
        lambda kind, payload, reliable: events.append((kind, payload, reliable)),
        every_n_steps=4,
    )
    for step in (3, 4, 5):
        callback._consume(
            [
                Record(
                    kind="train_step",
                    tag="train_loss",
                    value=float("inf"),
                    step=step,
                    epoch=1,
                ),
                Record(kind="train_step", tag="lr", value=0.001, step=step, epoch=1),
            ]
        )
    assert [(payload["global_step"], reliable) for _, payload, reliable in events] == [
        (3, True),
        (4, False),
    ]
    assert events[0][1]["metrics"] == {"train_loss": float("inf"), "lr": 0.001}


def test_dashboard_reports_validation_configuration() -> None:
    events: list[Dict[str, Any]] = []
    for configured in (True, False):
        callback = DashboardCallback(
            lambda kind, payload, reliable: events.append(payload),
            validation_configured=configured,
        )
        callback.on_train_start(FakeTrainer(), FakeModel())
        assert events[-1]["validation_configured"] is configured


def test_dashboard_sampling_only_does_not_emit_validation_scalars() -> None:
    events: list[tuple[str, Dict[str, Any]]] = []
    trainer = FakeTrainer()
    model = FakeModel()
    for configured in (False, True):
        callback = DashboardCallback(
            lambda kind, payload, reliable: events.append((kind, payload)),
            validation_configured=configured,
        )
        if configured:
            model.last_epoch_avg = {}
        callback.on_validation_epoch_end(trainer, model)
        assert len(events) == int(configured)
    assert events[0][0] == "validation_epoch_end"
    assert events[0][1]["metrics"] == {}

    class SecondaryTrainer(FakeTrainer):
        def is_main_process(self) -> bool:
            return False

    secondary = SecondaryTrainer()
    callback.setup(secondary, model, "fit")
    callback.on_train_start(secondary, model)
    callback.on_validation_epoch_end(secondary, model)
    assert len(events) == 1
