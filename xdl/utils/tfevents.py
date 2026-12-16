"""
原生 tfevents 写入 (纯 Python, 不依赖 tensorboard 包).

帧格式与 TensorBoard 约定一致: TFRecord (8B 长度 + masked CRC32C + payload +
masked CRC32C), payload 为 Event protobuf (wall_time=1 double, step=2 varint,
summary=5 message; Summary.value=1; Value.tag=1 string, simple_value=2 float).
dashboard 的 internal/tbreader 与 TensorBoard 本体均可回读.

只写标量: 直方图/图像/图结构等仍由 tensorboard 包 (若安装) 承担.
写入缓冲在内存, flush/close 才落盘, 故事件路径无逐条 IO.
"""

import os
import socket
import struct
import time
from pathlib import Path
from types import TracebackType
from typing import Optional, Type

__all__ = ["TfeventsWriter", "masked_crc32c"]

# Castagnoli (CRC32C) 反射表, 与 TFRecord / dashboard tbreader 一致.
_CRC_TABLE = []
for _byte in range(256):
    _crc = _byte
    for _ in range(8):
        _crc = (_crc >> 1) ^ (0x82F63B78 if _crc & 1 else 0)
    _CRC_TABLE.append(_crc)


def masked_crc32c(data: bytes) -> int:
    """TFRecord 的 masked CRC32C."""
    crc = 0xFFFFFFFF
    for byte in data:
        crc = _CRC_TABLE[(crc ^ byte) & 0xFF] ^ (crc >> 8)
    crc ^= 0xFFFFFFFF
    return ((crc >> 15) | (crc << 17)) + 0xA282EAD8 & 0xFFFFFFFF


def _varint(value: int) -> bytes:
    out = bytearray()
    while value >= 0x80:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def _key(field: int, wire: int) -> bytes:
    return _varint((field << 3) | wire)


def _bytes_field(field: int, data: bytes) -> bytes:
    return _key(field, 2) + _varint(len(data)) + data


def _double_field(field: int, value: float) -> bytes:
    return _key(field, 1) + struct.pack("<d", value)


def _float_field(field: int, value: float) -> bytes:
    return _key(field, 5) + struct.pack("<f", value)


def encode_scalar_event(wall_time: float, step: int, tag: str, value: float) -> bytes:
    """Event protobuf: 单标量 summary."""
    value_msg = _bytes_field(1, tag.encode("utf-8")) + _float_field(2, value)
    summary = _bytes_field(1, value_msg)
    return (
        _double_field(1, wall_time)
        + _key(2, 0)
        + _varint(step)
        + _bytes_field(5, summary)
    )


def frame(payload: bytes) -> bytes:
    """TFRecord 帧: 长度 + masked CRC + payload + masked CRC."""
    header = struct.pack("<Q", len(payload))
    return (
        header
        + struct.pack("<I", masked_crc32c(header))
        + payload
        + struct.pack("<I", masked_crc32c(payload))
    )


class TfeventsWriter:
    """标量 tfevents writer, 接口对齐 SummaryWriter 的 scalars 子集.

    Args:
        log_dir: 事件文件目录 (自动创建).
        filename_suffix: 文件名附加后缀 (TB 惯例可空).
        flush_every: 缓冲多少条后自动落盘; <=0 表示仅手动 flush/close.
    """

    def __init__(
        self,
        log_dir: str | Path,
        filename_suffix: str = "",
        flush_every: int = 256,
    ) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.flush_every = flush_every
        self._buffer = bytearray()
        self._pending = 0
        self._closed = False
        wall = time.time()
        name = (
            f"events.out.tfevents.{int(wall)}.{socket.gethostname()}"
            f".{os.getpid()}.0{filename_suffix}"
        )
        self.path = self.log_dir / name
        self._file = open(self.path, "ab", buffering=0)

    def add_scalar(
        self,
        tag: str,
        scalar_value: float,
        global_step: int,
        walltime: Optional[float] = None,
    ) -> None:
        """缓冲一条标量事件 (无逐条 IO)."""
        if self._closed:
            raise RuntimeError("TfeventsWriter already closed")
        wall = time.time() if walltime is None else walltime
        self._buffer += frame(
            encode_scalar_event(wall, int(global_step), tag, float(scalar_value))
        )
        self._pending += 1
        if self.flush_every > 0 and self._pending >= self.flush_every:
            self.flush()

    def flush(self) -> None:
        """缓冲落盘 (os.write 单次)."""
        if self._buffer:
            self._file.write(bytes(self._buffer))
            self._buffer.clear()
            self._pending = 0

    def close(self) -> None:
        """flush 并关闭文件."""
        if not self._closed:
            self.flush()
            self._file.close()
            self._closed = True

    def __enter__(self) -> "TfeventsWriter":
        return self

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc: Optional[BaseException],
        tb: Optional[TracebackType],
    ) -> None:
        self.close()
