"""Strict line-protocol tests for health-alert metric input."""

from __future__ import annotations

import io
import json
from typing import Never

from dashboard.worker.event_sink import EventSink


def reject_constant(value: str) -> Never:
    raise AssertionError(f"Non-standard JSON token: {value}")


def test_metric_events_keep_finite_siblings_and_label_dropped_values() -> None:
    sink = EventSink()
    metrics = {
        "train_loss": float("nan"),
        "val/loss": float("inf"),
        "grad": -float("inf"),
        "acc": 0.75,
    }
    for event_type in ("metrics", "train_epoch_end", "validation_epoch_end"):
        sink.emit(event_type, {"global_step": 3, "metrics": metrics}, reliable=True)
    sink.close()
    stream = io.StringIO()
    sink.run(stream)
    for line in stream.getvalue().splitlines():
        record = json.loads(line.split("\t", 1)[1], parse_constant=reject_constant)
        assert record["payload"]["metrics"] == {"acc": 0.75}
        assert record["payload"]["non_finite_metrics"] == {
            "train_loss": "NaN",
            "val/loss": "+Inf",
            "grad": "-Inf",
        }
    assert len(stream.getvalue().splitlines()) == 3
    assert len(metrics) == 4
