"""原生 tfevents writer 测试: 帧/CRC/protobuf 往返 + 回调总线消费回退."""

import struct
import time
from pathlib import Path

import pytest

from xdl.utils.tfevents import TfeventsWriter, encode_scalar_event, frame, masked_crc32c


def _read_varint(data: bytes, pos: int) -> tuple[int, int]:
    value = 0
    shift = 0
    while True:
        byte = data[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, pos
        shift += 7


def _walk(data: bytes):
    """极简 protobuf walker: yield (field, wire, payload_or_number)."""
    pos = 0
    while pos < len(data):
        key, pos = _read_varint(data, pos)
        field, wire = key >> 3, key & 7
        if wire == 0:
            value, pos = _read_varint(data, pos)
            yield field, wire, value
        elif wire == 1:
            yield field, wire, struct.unpack_from("<d", data, pos)[0]
            pos += 8
        elif wire == 2:
            length, pos = _read_varint(data, pos)
            yield field, wire, data[pos : pos + length]
            pos += length
        elif wire == 5:
            yield field, wire, struct.unpack_from("<f", data, pos)[0]
            pos += 4
        else:
            raise AssertionError(f"unexpected wire {wire}")


def _decode_events(blob: bytes) -> list[dict]:
    events = []
    pos = 0
    while pos < len(blob):
        length = struct.unpack_from("<Q", blob, pos)[0]
        header = blob[pos : pos + 8]
        assert struct.unpack_from("<I", blob, pos + 8)[0] == masked_crc32c(header)
        payload = blob[pos + 12 : pos + 12 + length]
        assert struct.unpack_from("<I", blob, pos + 12 + length)[0] == masked_crc32c(
            payload
        )
        pos += 12 + length + 4
        event = {}
        for field, wire, value in _walk(payload):
            if field == 1 and wire == 1:
                event["wall"] = value
            elif field == 2 and wire == 0:
                event["step"] = value
            elif field == 5 and wire == 2:
                for f2, w2, v2 in _walk(value):
                    if f2 == 1 and w2 == 2:
                        for f3, w3, v3 in _walk(v2):
                            if f3 == 1 and w3 == 2:
                                event["tag"] = v3.decode()
                            elif f3 == 2 and w3 == 5:
                                event["value"] = v3
        events.append(event)
    return events


def test_crc32c_matches_known_vector() -> None:
    # CRC32C("123456789") = 0xE3069283 (Castagnoli 标准校验向量).
    assert (
        masked_crc32c(b"123456789") & 0xFFFFFFFF
        == (((0xE3069283 >> 15) | (0xE3069283 << 17)) + 0xA282EAD8) & 0xFFFFFFFF
    )


def test_writer_roundtrip(tmp_path: Path) -> None:
    writer = TfeventsWriter(tmp_path, flush_every=0)
    for step in range(100):
        writer.add_scalar(
            "train/loss", step / 100.0, step, walltime=1700000000.0 + step
        )
    writer.close()
    files = list(tmp_path.glob("events.out.tfevents.*"))
    assert len(files) == 1
    events = _decode_events(files[0].read_bytes())
    assert len(events) == 100
    for step, event in enumerate(events):
        assert event["tag"] == "train/loss"
        assert event["step"] == step
        assert event["value"] == pytest.approx(step / 100.0, abs=1e-6)
        assert event["wall"] == pytest.approx(1700000000.0 + step, abs=1e-3)


def test_writer_flush_batches_io(tmp_path: Path) -> None:
    writer = TfeventsWriter(tmp_path, flush_every=64)
    for step in range(63):
        writer.add_scalar("loss", 0.5, step)
    path = writer.path
    assert path.stat().st_size == 0  # 未达 flush 阈值, 仍在缓冲
    writer.add_scalar("loss", 0.5, 63)
    assert path.stat().st_size > 0  # 第 64 条触发落盘
    writer.close()
    assert len(_decode_events(path.read_bytes())) == 64


def test_closed_writer_rejects(tmp_path: Path) -> None:
    writer = TfeventsWriter(tmp_path)
    writer.close()
    with pytest.raises(RuntimeError):
        writer.add_scalar("loss", 0.5, 0)


def test_encode_event_field_layout() -> None:
    payload = encode_scalar_event(1000.5, 7, "loss", 0.25)
    fields = {(f, w): v for f, w, v in _walk(payload)}
    assert fields[(1, 1)] == 1000.5
    assert fields[(2, 0)] == 7
    summary = fields[(5, 2)]
    value_msg = next(v for f, w, v in _walk(summary) if f == 1 and w == 2)
    inner = {(f, w): v for f, w, v in _walk(value_msg)}
    assert inner[(1, 2)] == b"loss"
    assert inner[(2, 5)] == pytest.approx(0.25)
    assert frame(payload)[12 : 12 + len(payload)] == payload


def test_tensorboard_callback_native_fallback(tmp_path: Path, monkeypatch) -> None:
    """无 tensorboard 时回调仍产出可读 tfevents (总线消费者路径)."""
    import xdl.callbacks.tensorboard_callback as tb_mod

    monkeypatch.setattr(tb_mod, "TENSORBOARD_AVAILABLE", False)
    monkeypatch.setattr(tb_mod, "SummaryWriter", None)
    from xdl.callbacks.tensorboard_callback import TensorBoardCallback
    from xdl.trainer.records import Record, RecordBus

    class FakeTrainer:
        def is_main_process(self) -> bool:
            return True

    class FakeCore:
        def __init__(self) -> None:
            self.record_bus = RecordBus()

    core = FakeCore()
    callback = TensorBoardCallback(log_dir=str(tmp_path), experiment_name="exp")
    callback.setup(FakeTrainer(), core, "fit")
    assert isinstance(callback.writer, TfeventsWriter)
    core.record_bus.start()
    try:
        for step in range(8):
            core.record_bus.publish(
                Record(kind="train_step", tag="loss", value=0.125, step=step)
            )
        core.record_bus.flush()
    finally:
        core.record_bus.stop()
    callback.teardown(FakeTrainer(), core, "fit")
    files = list((tmp_path / "exp").glob("events.out.tfevents.*"))
    assert len(files) == 1
    events = _decode_events(files[0].read_bytes())
    assert len(events) == 8
    assert all(
        e["tag"] == "train/loss" and e["value"] == pytest.approx(0.125) for e in events
    )
    assert [e["step"] for e in events] == list(range(8))
