"""进程内记录总线: 记录一次, 物化一次, 多消费者.

设计要点:
- ``CoreModel.log`` 只入队 (Tensor 延迟物化, 每 flush 窗口一次 GPU sync);
- 消费线程按 <=batch_size 条或 <=window_s 秒成批分发给订阅者;
- unreliable 记录队列满时丢弃并计数, reliable 记录阻塞入队不丢;
- 订阅者异常只禁用该订阅者, 不影响其他消费者;
- 控制台/SQLite/TB/W&B 都是总线视图, 不再各自提取指标.
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


@dataclass
class Record:
    """一条结构化记录, schema 与 dashboard 事件/metric_samples 对齐."""

    kind: str
    tag: str = ""
    value: Optional[float] = None
    step: int = 0
    epoch: int = 0
    wall: float = field(default_factory=time.time)
    payload: Dict[str, Any] = field(default_factory=dict)
    reliable: bool = False


Subscriber = Callable[[List[Record]], None]


class RecordBus:
    """非阻塞发布 + 单消费线程成批分发."""

    def __init__(
        self,
        maxsize: int = 8192,
        batch_size: int = 64,
        window_s: float = 0.05,
    ) -> None:
        self._queue: queue.Queue = queue.Queue(maxsize=maxsize)
        self._batch_size = max(1, int(batch_size))
        self._window_s = max(0.001, float(window_s))
        self._subscribers: List[Subscriber] = []
        self._failed: List[bool] = []
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._flush = threading.Event()
        self.dropped = 0
        self.dispatched = 0

    def subscribe(self, subscriber: Subscriber) -> None:
        self._subscribers.append(subscriber)
        self._failed.append(False)

    def publish(self, record: Record) -> None:
        if record.reliable:
            self._queue.put(record)
            return
        try:
            self._queue.put_nowait(record)
        except queue.Full:
            self.dropped += 1

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="xdl-record-bus", daemon=True
        )
        self._thread.start()

    def flush(self) -> None:
        self._flush.set()

    def stop(self, timeout: float = 5.0) -> None:
        if self._thread is None:
            return
        self.flush()
        self._stop.set()
        self._thread.join(timeout=timeout)
        self._thread = None

    def _drain(self, batch: List[Record]) -> None:
        while True:
            try:
                batch.append(self._queue.get_nowait())
            except queue.Empty:
                return

    def _run(self) -> None:
        while not self._stop.is_set():
            batch: List[Record] = []
            deadline = time.monotonic() + self._window_s
            while len(batch) < self._batch_size:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    # 短轮询: stop() 能在 <=50ms 内打断等待, 避免 join 超时竞态.
                    batch.append(self._queue.get(timeout=min(remaining, 0.05)))
                except queue.Empty:
                    break
            if self._flush.is_set():
                self._drain(batch)
                self._flush.clear()
            if batch:
                self._dispatch(batch)
        batch = []
        self._drain(batch)
        if batch:
            self._dispatch(batch)

    def _dispatch(self, batch: List[Record]) -> None:
        self.dispatched += len(batch)
        for index, subscriber in enumerate(self._subscribers):
            if self._failed[index]:
                continue
            try:
                subscriber(batch)
            except Exception:
                self._failed[index] = True


__all__ = ["Record", "RecordBus", "Subscriber"]
