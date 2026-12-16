"""Low-overhead scalar and lifecycle event callback for dashboard workers."""

from __future__ import annotations

import logging
import math
import time
from typing import Any, Callable, Dict, Mapping

from xdl.trainer.records import Record

from .base import Callback

logger = logging.getLogger(__name__)
EventSink = Callable[[str, Dict[str, Any], bool], None]


class DashboardCallback(Callback):
    """Send scalar metrics and lifecycle changes to a non-blocking event sink.

    The sink must enqueue events quickly; it must not perform network or large
    file I/O inline. Tensor values are intentionally not materialized here,
    because doing so can synchronize an accelerator device.
    """

    def __init__(
        self,
        emit: EventSink,
        *,
        every_n_steps: int = 1,
        interval_s: float = 2.0,
        priority: int = 950,
        validation_configured: bool | None = None,
    ) -> None:
        super().__init__(priority=priority)
        if every_n_steps < 1:
            raise ValueError("every_n_steps must be >= 1")
        self.emit = emit
        self.validation_configured = validation_configured
        self.every_n_steps = int(every_n_steps)
        self.interval_s = max(0.0, float(interval_s))
        self._last_metric_emit = 0.0
        self._enabled = True
        self._sink_failed = False

    def setup(self, trainer: Any, core_module: Any, stage: str) -> None:
        del stage
        is_main = getattr(trainer, "is_main_process", None)
        self._enabled = bool(is_main() if callable(is_main) else True)
        self._last_metric_emit = 0.0
        bus = getattr(core_module, "record_bus", None)
        if bus is not None and self._enabled:
            bus.subscribe(self._consume)

    def _consume(self, batch: Any) -> None:
        """总线消费者: 把 train_step 记录按 step 聚合成 metrics 事件 (限频)."""
        grouped: Dict[int, Dict[str, float]] = {}
        epochs: Dict[int, int] = {}
        for record in batch:
            if record.kind != "train_step" or record.value is None:
                continue
            if record.step <= 0 or record.step % self.every_n_steps:
                continue
            grouped.setdefault(record.step, {})[record.tag] = record.value
            epochs[record.step] = record.epoch
        for step, metrics in grouped.items():
            self._last_metric_emit = time.monotonic()
            self._emit(
                "metrics",
                {"global_step": step, "epoch": epochs[step], "metrics": metrics},
                reliable=False,
            )

    def on_train_start(self, trainer: Any, core_module: Any) -> None:
        del core_module
        configured = self._validation_configured(trainer)
        self._emit(
            "run_state",
            {
                "state": "running",
                "epoch": trainer.current_epoch,
                "global_step": trainer.global_step,
                "total_train_steps": trainer.total_train_steps,
                **(
                    {"validation_configured": configured}
                    if configured is not None
                    else {}
                ),
            },
            reliable=True,
        )

    def on_train_epoch_end(self, trainer: Any, core_module: Any) -> None:
        metrics = self._numeric_metrics(getattr(core_module, "last_epoch_avg", {}))
        payload = {
            "global_step": int(trainer.global_step),
            "epoch": int(trainer.current_epoch),
            "metrics": metrics,
        }
        self._emit("train_epoch_end", payload, reliable=True)
        self._publish_epoch(core_module, "train_epoch", payload)

    def on_validation_epoch_end(
        self,
        trainer: Any,
        core_module: Any,
        outputs: Any = None,
        **kwargs: Any,
    ) -> None:
        del outputs, kwargs
        if self._validation_configured(trainer) is False:
            return
        metrics = self._numeric_metrics(getattr(core_module, "last_epoch_avg", {}))
        payload = {
            "global_step": int(trainer.global_step),
            "epoch": int(trainer.current_epoch),
            "metrics": metrics,
        }
        self._emit("validation_epoch_end", payload, reliable=True)
        self._publish_epoch(core_module, "val_epoch", payload)

    def _publish_epoch(
        self, core_module: Any, kind: str, payload: Dict[str, Any]
    ) -> None:
        bus = getattr(core_module, "record_bus", None)
        if bus is not None:
            bus.publish(
                Record(
                    kind=kind,
                    step=payload["global_step"],
                    epoch=payload["epoch"],
                    payload=payload,
                    reliable=True,
                )
            )

    def _validation_configured(self, trainer: Any) -> bool | None:
        if self.validation_configured is not None:
            return self.validation_configured
        return getattr(trainer, "validation_configured", None)

    def on_train_end(self, trainer: Any, core_module: Any) -> None:
        del core_module
        stopping = bool(getattr(trainer, "should_stop", False))
        control = getattr(trainer, "control", None)
        checkpoint_requested = bool(
            getattr(control, "save_checkpoint_requested", False)
        )
        self._emit(
            "run_state",
            {
                "state": "stopping" if stopping else "succeeded",
                "global_step": int(trainer.global_step),
                "epoch": int(trainer.current_epoch),
                "checkpoint_requested": checkpoint_requested,
            },
            reliable=True,
        )

    def on_fit_end(self, trainer: Any, core_module: Any) -> None:
        del core_module
        self._emit(
            "run_finished",
            {
                "global_step": int(trainer.global_step),
                "epoch": int(trainer.current_epoch),
                "stopped": bool(getattr(trainer, "should_stop", False)),
            },
            reliable=True,
        )

    def on_exception(
        self, trainer: Any, core_module: Any, exception: Exception
    ) -> None:
        del core_module
        self._emit(
            "run_error",
            {
                "global_step": int(getattr(trainer, "global_step", 0)),
                "epoch": int(getattr(trainer, "current_epoch", 0)),
                "error_type": type(exception).__name__,
                "message": str(exception),
            },
            reliable=True,
        )

    def _emit(
        self, event_type: str, payload: Dict[str, Any], *, reliable: bool
    ) -> None:
        if not self._enabled or self._sink_failed:
            return
        try:
            self.emit(event_type, payload, reliable)
        except Exception:
            self._sink_failed = True
            logger.warning(
                "Dashboard event sink failed; disabling callback", exc_info=True
            )

    @staticmethod
    def _numeric_metrics(metrics: Any) -> Dict[str, float]:
        if not isinstance(metrics, Mapping):
            return {}
        result: Dict[str, float] = {}
        for key, value in metrics.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            numeric = float(value)
            if math.isfinite(numeric):
                result[str(key)] = numeric
        return result


__all__ = ["DashboardCallback", "EventSink"]
