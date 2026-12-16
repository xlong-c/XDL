"""总线驱动的控制台渲染器: 记录流的视图, 不走 loguru 热路径.

限频单行输出 (每 N step 或 >=min_interval_s), tqdm 活跃时走 tqdm.write,
epoch/验证摘要立即打印. 每条输出 ~1µs 级, 不做 pickle/跨线程 enqueue.
"""

from __future__ import annotations

import sys
import time
from typing import Any, Dict, List, Optional

from xdl.trainer.records import Record


class ConsoleRecordRenderer:
    """订阅 RecordBus, 把 train/val step 与 epoch 记录渲染成控制台行."""

    def __init__(
        self,
        log_frequency: int = 50,
        min_interval_s: float = 0.2,
        log_train: bool = True,
        log_validation: bool = True,
        metric_keys: Optional[List[str]] = None,
    ) -> None:
        self.log_frequency = max(1, int(log_frequency))
        self.min_interval_s = max(0.0, float(min_interval_s))
        self.log_train = bool(log_train)
        self.log_validation = bool(log_validation)
        self.metric_keys = metric_keys
        self._last_step = 0
        self._last_emit = 0.0

    def __call__(self, batch: List[Record]) -> None:
        for record in batch:
            if record.kind == "train_step":
                self._step_line(record, "train")
            elif record.kind == "val_step":
                self._step_line(record, "val")
            elif record.kind in ("train_epoch", "val_epoch"):
                self._epoch_line(record)

    def _step_line(self, record: Record, phase: str) -> None:
        if phase == "train" and not self.log_train:
            return
        if phase == "val" and not self.log_validation:
            return
        if record.step <= 0 or record.step % self.log_frequency:
            return
        now = time.monotonic()
        if (
            record.step == self._last_step
            and now - self._last_emit < self.min_interval_s
        ):
            return
        self._last_step = record.step
        self._last_emit = now
        self._write(
            f"[{phase} step {record.step} ep {record.epoch}] {record.tag} {record.value:.4f}"
        )

    def _epoch_line(self, record: Record) -> None:
        metrics: Dict[str, Any] = record.payload.get("metrics", {})
        if self.metric_keys:
            metrics = {k: v for k, v in metrics.items() if k in self.metric_keys}
        if not metrics:
            return
        body = " | ".join(
            f"{k} {v:.4f}" for k, v in metrics.items() if isinstance(v, (int, float))
        )
        label = "train" if record.kind == "train_epoch" else "val"
        self._write(f"[{label} epoch {record.epoch}] {body}")

    @staticmethod
    def _write(line: str) -> None:
        try:
            from tqdm import tqdm

            if getattr(tqdm, "_instances", None):
                tqdm.write(line)
                return
        except Exception:
            pass
        sys.stdout.write(line + "\n")
        sys.stdout.flush()


__all__ = ["ConsoleRecordRenderer"]
