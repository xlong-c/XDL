"""Tests for bounded dashboard event and control channels."""

from __future__ import annotations

import io
import json
import threading
import time
from pathlib import Path
from typing import Any

from dashboard.worker.control_file import ControlFileWatcher
from dashboard.worker.event_sink import EventSink
from xdl.trainer import TrainerControl


def test_event_sink_preserves_metric_samples_and_reliable_events() -> None:
    sink = EventSink(max_reliable_events=4)
    sink.emit("run_state", {"state": "running"}, reliable=True)
    sink.emit("metrics", {"global_step": 1}, reliable=False)
    sink.emit("metrics", {"global_step": 2}, reliable=False)
    sink.close()
    stream = io.StringIO()

    sink.run(stream)
    records = [
        json.loads(line.split("\t", 1)[1]) for line in stream.getvalue().splitlines()
    ]

    assert [record["type"] for record in records] == ["run_state", "metrics", "metrics"]
    assert [record["payload"]["global_step"] for record in records[1:]] == [1, 2]
    assert sink.dropped_metric_events == 0


def test_control_file_watcher_applies_only_new_commands(tmp_path: Path) -> None:
    control_path = tmp_path / "control.json"
    control = TrainerControl()
    watcher = ControlFileWatcher(control_path, control, interval_s=0.05)
    watcher.start()
    try:
        control_path.write_text(
            json.dumps({"seq": 1, "command": "pause"}), encoding="utf-8"
        )
        deadline = time.monotonic() + 1
        while control.state != "paused" and time.monotonic() < deadline:
            time.sleep(0.01)
        assert control.state == "paused"

        control_path.write_text(
            json.dumps({"seq": 2, "command": "resume"}), encoding="utf-8"
        )
        deadline = time.monotonic() + 1
        while control.state != "running" and time.monotonic() < deadline:
            time.sleep(0.01)
        assert control.state == "running"
    finally:
        watcher.stop()


def test_event_sink_emit_does_not_wait_for_slow_stream() -> None:
    class SlowStream:
        def write(self, value: str) -> int:
            del value
            time.sleep(0.2)
            return 1

        def flush(self) -> None:
            return None

    sink = EventSink(max_reliable_events=4)
    writer = threading.Thread(target=sink.run, kwargs={"stream": SlowStream()})
    writer.start()
    start = time.monotonic()
    for step in range(100):
        sink.emit("metrics", {"global_step": step}, reliable=False)
    elapsed = time.monotonic() - start
    sink.close()
    writer.join(timeout=2)

    assert elapsed < 0.1
    assert sink.dropped_metric_events > 0


def test_sink_flushes_once_per_drain_batch() -> None:
    class CountingStream:
        def __init__(self) -> None:
            self.flushes = 0
            self.lines: list[str] = []

        def write(self, value: str) -> int:
            self.lines.extend(value.splitlines())
            return len(value)

        def flush(self) -> None:
            self.flushes += 1

    sink = EventSink()
    stream = CountingStream()
    writer = threading.Thread(target=sink.run, kwargs={"stream": stream})
    writer.start()
    for step in range(200):
        sink.emit("metrics", {"global_step": step}, reliable=False)
    sink.close()
    writer.join(timeout=2)
    assert len(stream.lines) == 200
    assert stream.flushes < 200
