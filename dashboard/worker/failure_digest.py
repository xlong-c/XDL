"""Keep a bounded copy of Python stderr without changing the worker log."""

from __future__ import annotations

import threading
from typing import Any, TextIO

TAIL_BYTES = 16 * 1024
TAIL_LINES = 40


class StderrTail:
    def __init__(self, stream: TextIO) -> None:
        self._stream = stream
        self._tail = bytearray()
        self._lock = threading.Lock()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)

    def write(self, text: str) -> int:
        chunk = text[-TAIL_BYTES:].encode("utf-8", errors="replace")
        with self._lock:
            written = self._stream.write(text)
            self._tail.extend(chunk[-TAIL_BYTES:])
            del self._tail[:-TAIL_BYTES]
        return written

    def text(self) -> str:
        with self._lock:
            lines = self._tail.decode("utf-8", errors="ignore").splitlines()
        return "\n".join(lines[-TAIL_LINES:])
