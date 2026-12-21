"""Tests for bounded failure details without changing worker logs."""

from __future__ import annotations

import io
import json

import pytest

from dashboard.worker import train_worker
from dashboard.worker.event_sink import EventSink
from dashboard.worker.failure_digest import TAIL_BYTES, TAIL_LINES, StderrTail


def test_stderr_tail_keeps_raw_stream_and_bounds_utf8() -> None:
    stream = io.StringIO()
    tail = StderrTail(stream)
    text = "a" + "界" * TAIL_BYTES + "RuntimeError\n"
    assert tail.write(text) == len(text)
    tail.flush()
    assert stream.getvalue() == text
    assert tail.text().endswith("RuntimeError")
    assert len(tail.text().encode("utf-8")) <= TAIL_BYTES


def test_stderr_tail_retains_only_last_lines() -> None:
    tail = StderrTail(io.StringIO())
    for i in range(TAIL_LINES + 12):
        tail.write(f"{i}\n")
    assert tail.text().splitlines() == [str(i) for i in range(12, TAIL_LINES + 12)]


def test_last_batch_is_available_even_when_metrics_queue_drops_samples() -> None:
    sink = EventSink(max_reliable_events=1)
    assert sink.last_batch() is None
    sink.emit("metrics", {"global_step": 1, "epoch": 1})
    sink.emit("metrics", {"global_step": 8, "epoch": 2, "loss": 3.0})
    sink.emit("worker_error", {"global_step": 9}, reliable=True)
    assert sink.dropped_metric_events == 1
    assert sink.last_batch() == {"global_step": 8, "epoch": 2}


def test_failed_worker_emits_digest_before_compatible_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail(manifest: object, sink: EventSink, *, report_error: bool) -> int:
        assert manifest == {}
        assert not report_error
        sink.emit("metrics", {"global_step": 3, "epoch": 1})
        raise RuntimeError("synthetic CPU training error")

    monkeypatch.setenv(train_worker.MANIFEST_ENV, "test-manifest")
    monkeypatch.setattr(train_worker, "_load_manifest", lambda _path: {})
    monkeypatch.setattr(train_worker, "run_worker", fail)
    # Avoid changing process-global logging configuration for subsequent tests.
    monkeypatch.setattr(train_worker.logging, "basicConfig", lambda **_options: None)

    assert train_worker.main() == 1
    captured = capsys.readouterr()
    events = [json.loads(line.split("\t", 1)[1]) for line in captured.out.splitlines()]
    reliable = [event for event in events if event["reliable"]]
    assert [event["type"] for event in reliable] == ["run_state", "worker_error"]
    digest = reliable[0]["payload"]["failure_digest"]
    assert digest["exception_type"] == "RuntimeError"
    assert digest["last_batch"] == {"global_step": 3, "epoch": 1}
    assert "Traceback (most recent call last)" in digest["stderr_tail"]
    assert "RuntimeError: synthetic CPU training error" in captured.err
