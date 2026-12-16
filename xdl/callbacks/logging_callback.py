"""
日志记录回调系统

提供自动化的日志记录功能, 基于标准Python logging系统.
"""

import contextlib
import os
import sys
import time
from typing import Any, Optional

from loguru import logger

from .base import Callback
from .console_renderer import ConsoleRecordRenderer


class LoggingCallback(Callback):
    """
    使用 loguru 记录训练指标的回调系统

    功能:
    - 自动记录训练和验证指标
    - 支持控制台彩色输出和文件记录
    - 自动日志滚动 (Rotation),过期清理 (Retention) 和压缩 (Compression)
    - 异步非阻塞日志写入
    """

    def __init__(
        self,
        log_frequency: int = 50,
        log_val_metrics: bool = True,
        log_train_metrics: bool = True,
        log_learning_rate: bool = True,
        log_dir: Optional[str] = None,
        log_filename: Optional[str] = None,
        rotation: str = "500 MB",
        retention: str = "10 days",
        compression: str = "zip",
        enable_console: bool = False,
    ):
        """
        初始化 loguru 日志回调

        Args:
            log_frequency: 日志记录频率(每N个step记录一次)
            log_val_metrics: 是否记录验证指标
            log_train_metrics: 是否记录训练指标
            log_learning_rate: 是否记录学习率
            log_dir: 日志文件存储目录
            log_filename: 日志文件名
            rotation: 日志滚动条件 (e.g. "500 MB", "12:00", "1 week")
            retention: 日志保留时间 (e.g. "10 days")
            compression: 日志压缩格式 (e.g. "zip", "tar.gz")
            enable_console: 是否在控制台显示日志
        """
        super().__init__()
        self.log_frequency = log_frequency
        self.log_val_metrics = log_val_metrics
        self.log_train_metrics = log_train_metrics
        self.log_learning_rate = log_learning_rate
        self.log_dir = log_dir
        self.log_filename = log_filename
        self.rotation = rotation
        self.retention = retention
        self.compression = compression
        self.enable_console = enable_console

        # 内部状态
        self.train_batch_count = 0
        self.val_batch_count = 0
        self.epoch_start_time = 0
        self._handler_id = None
        self._enabled = False

    def setup(self, trainer: Any, core_module: Any, stage: str):
        """配置 loguru 处理器"""
        # DDP 下只让主进程写日志文件/控制台.
        is_main = (
            trainer.is_main_process() if hasattr(trainer, "is_main_process") else True
        )
        self._enabled = bool(is_main)
        if not self._enabled:
            return
        if self._handler_id is not None:
            return

        # 移除默认的处理器 (通常 ID 为 0),避免冗余的模块名和行号显示
        with contextlib.suppress(ValueError):
            logger.remove(0)

        # 1. 添加简洁的控制台处理器
        if self.enable_console:
            console_format = "<green>{time:HH:mm:ss}</green> | <level>{message}</level>"
            logger.add(sys.stdout, format=console_format, colorize=True, level="INFO")

        # 2. 获取有效的日志目录
        effective_log_dir = self.log_dir
        if not effective_log_dir and hasattr(trainer, "log_dir"):
            effective_log_dir = trainer.log_dir

        if not effective_log_dir:
            effective_log_dir = os.path.join("others", "logs")

        os.makedirs(effective_log_dir, exist_ok=True)

        # 确定文件名
        effective_filename = (
            self.log_filename or f"train_{time.strftime('%Y%m%d_%H%M%S')}.log"
        )
        log_path = os.path.join(effective_log_dir, effective_filename)

        # 3. 添加文件处理器
        self._handler_id = logger.add(
            log_path,
            rotation=self.rotation,
            retention=self.retention,
            compression=self.compression,
            level="INFO",
            enqueue=True,
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <7} | {message}",
            encoding="utf-8",
        )

        logger.info(f"Loguru 日志系统已就绪 (文件: {log_path})")

        # 每步指标不再走 loguru (enqueue ~121µs/条); 控制台改由总线渲染器限频输出.
        bus = getattr(core_module, "record_bus", None)
        if bus is not None:
            bus.subscribe(
                ConsoleRecordRenderer(
                    log_frequency=self.log_frequency,
                    log_train=self.log_train_metrics,
                    log_validation=self.log_val_metrics,
                )
            )

    def teardown(self, trainer: Any, core_module: Any, stage: str):
        """移除 loguru 处理器"""
        self._enabled = False
        if self._handler_id is not None:
            logger.remove(self._handler_id)
            self._handler_id = None

    def on_train_start(self, trainer, core_module):
        """训练开始时的钩子"""
        if not self._enabled:
            return
        logger.info("🚀 训练开始")

    def on_train_epoch_start(self, trainer, core_module):
        """训练epoch开始时的钩子"""
        if not self._enabled:
            return
        self.epoch_start_time = time.time()
        self.train_batch_count = 0
        logger.info(f"📅 开始训练 Epoch {core_module.current_epoch}")

    def on_train_batch_start(
        self, trainer, core_module, batch, batch_idx, dataloader_idx=0
    ):
        """训练批次开始时的钩子"""
        if not self._enabled:
            return
        self.train_batch_count += 1

    def on_train_batch_end(
        self, trainer, core_module, outputs, batch, batch_idx, dataloader_idx=0
    ):
        """已退役: 每步指标由 RecordBus 的 ConsoleRecordRenderer 限频输出."""
        del trainer, core_module, outputs, batch, batch_idx, dataloader_idx

    def on_validation_epoch_start(self, trainer, core_module):
        """验证epoch开始时的钩子"""
        self.val_batch_count = 0
        if not self._enabled or not self.log_val_metrics:
            return
        logger.info(f"🔍 开始验证 Epoch {core_module.current_epoch}")

    def on_validation_batch_end(
        self, trainer, core_module, outputs, batch, batch_idx, dataloader_idx=0
    ):
        """已退役: 验证步指标由总线渲染器输出."""
        del trainer, core_module, outputs, batch, batch_idx, dataloader_idx

    def on_train_epoch_end(self, trainer, core_module):
        """已退役: epoch 摘要由总线渲染器输出."""
        del trainer, core_module

    def on_validation_epoch_end(self, trainer, core_module):
        """已退役: 验证摘要由总线渲染器输出."""
        del trainer, core_module

    def on_train_end(self, trainer, core_module):
        """训练结束时的钩子"""
        if not self._enabled:
            return
        logger.info("🏁 训练任务结束")


class SystemStatsCallback(Callback):
    """
    系统性能监控回调 (Loguru 版)
    """

    def __init__(self, log_frequency: int = 100):
        super().__init__()
        self.log_frequency = log_frequency
        self.last_time = time.time()

    def on_train_batch_end(
        self, trainer, core_module, outputs, batch, batch_idx, dataloader_idx=0
    ):
        """记录系统状态"""
        if not getattr(self, "_enabled", True):
            return
        step = getattr(trainer, "global_step", batch_idx)
        if step % self.log_frequency != 0:
            return

        current_time = time.time()
        time_elapsed = current_time - self.last_time
        self.last_time = current_time

        stats = {}
        if time_elapsed > 0:
            stats["it/s"] = self.log_frequency / time_elapsed

        try:
            import torch

            device = getattr(trainer, "device", None)
            device_type = getattr(device, "type", None)
            if device_type is None and isinstance(device, str):
                device_type = device.split(":", 1)[0].lower()
            if device_type == "xpu":
                candidates = [getattr(torch, "xpu", None)]
            elif device_type == "cuda":
                candidates = [getattr(torch, "cuda", None)]
            else:
                candidates = [getattr(torch, "cuda", None), getattr(torch, "xpu", None)]
            for backend in candidates:
                is_available = getattr(backend, "is_available", None)
                if backend is None or not callable(is_available):
                    continue
                if not is_available():
                    continue
                for i in range(backend.device_count()):
                    mem = backend.memory_allocated(i) / 1024**3
                    stats[f"gpu{i}_mem_gb"] = mem
                break
        except Exception:
            pass

        if stats:
            stats_str = " | ".join([f"{k}: {v:.2f}" for k, v in stats.items()])
            logger.info(f"💻 System - {stats_str}")


# 导出所有回调类
__all__ = ["LoggingCallback", "SystemStatsCallback"]
