"""
TensorBoard日志回调

负责将训练和验证过程中的指标记录到TensorBoard.
tfevents 写入优先用 tensorboard 包 (若安装, 含 hparams/text/graph);
未安装时回退 xdl.utils.tfevents 原生纯 Python writer (仅标量),
因此无 tensorboard 依赖也能产出 TB / dashboard tbreader 可读的 tfevents.
"""

from pathlib import Path
from typing import Any, Dict, Optional

# 尝试导入TensorBoard
try:
    from torch.utils.tensorboard.writer import SummaryWriter

    TENSORBOARD_AVAILABLE = True
except ImportError:
    SummaryWriter = None
    TENSORBOARD_AVAILABLE = False

import contextlib

from ..utils.tfevents import TfeventsWriter
from .base import Callback


class TensorBoardCallback(Callback):
    """
    TensorBoard日志回调

    功能:
    - 将训练和验证指标记录到TensorBoard
    - 内置独立的步数记录器
    - 支持训练按步记录, 验证按epoch记录的策略
    - 自动处理指标前缀(train/和val/)
    """

    def __init__(
        self,
        log_dir: str = "./others/logs/tensorboard",
        experiment_name: str = "experiment",
        log_frequency: int = 1,
        log_train: bool = True,
        log_validation: bool = True,
        log_validation_frequency: str = "epoch",  # "epoch" 或 "step"
        flush_frequency: int = 100,
        metric_prefix: bool = True,
    ):
        """
        初始化TensorBoard日志回调

        Args:
            log_dir: TensorBoard日志目录
            experiment_name: 实验名称
            log_frequency: 训练日志记录频率(每N个batch记录一次)
            log_train: 是否记录训练日志
            log_validation: 是否记录验证日志
            log_validation_frequency: 验证日志记录频率, "epoch"或"step"
            flush_frequency: 数据刷新到磁盘的频率
            metric_prefix: 是否自动添加指标前缀(train/和val/)
        """
        super().__init__(priority=150)  # 中高优先级
        self.log_dir = Path(log_dir)
        self.experiment_name = experiment_name
        self.log_frequency = log_frequency
        self.log_train = log_train
        self.log_validation = log_validation
        self.log_validation_frequency = log_validation_frequency
        self.flush_frequency = flush_frequency
        self.metric_prefix = metric_prefix

        # 内置步数记录器
        self.train_step = 0
        self.val_step = 0
        self.train_batch_count = 0
        self.val_batch_count = 0
        self.last_flush_step = 0

        # TensorBoard writer
        self.writer: Optional[Any] = None
        self._enabled = False

        # 缓存超参数
        self.hparams_cache: Dict[str, Any] = {}

    def setup(self, trainer, core_module, stage: str):
        """初始化计数器"""
        # DDP 下只让主进程创建 writer, 避免多个进程写同一目录互相覆盖.
        is_main = (
            trainer.is_main_process() if hasattr(trainer, "is_main_process") else True
        )
        self._enabled = bool(is_main)

        if self._enabled:
            # 创建实验目录
            experiment_dir = self.log_dir / self.experiment_name
            experiment_dir.mkdir(parents=True, exist_ok=True)
            if TENSORBOARD_AVAILABLE and SummaryWriter is not None:
                self.writer = SummaryWriter(str(experiment_dir))
                print(f"TensorBoard日志目录: {experiment_dir}")
            else:
                # 原生回退: 仅标量, 无 tensorboard 依赖.
                self.writer = TfeventsWriter(experiment_dir)
                print(f"TensorBoard日志目录 (原生 tfevents writer): {experiment_dir}")
            print(f"查看TensorBoard: tensorboard --logdir={experiment_dir}")

        # 重置计数器
        self.train_step = 0
        self.val_step = 0
        self.train_batch_count = 0
        self.val_batch_count = 0
        self.last_flush_step = 0

        # 导出适配器: 消费总线记录, 不再自行提取指标.
        bus = getattr(core_module, "record_bus", None)
        if bus is not None and self.writer is not None:
            bus.subscribe(self._consume)

    def _consume(self, batch):
        """总线消费者: 把记录导出为 tfevents scalars (异步降级, 非第一公民)."""
        if self.writer is None:
            return
        for record in batch:
            if record.kind == "train_step" and self.log_train:
                if record.step % self.log_frequency:
                    continue
                name = record.tag
                if self.metric_prefix and not name.startswith("train/"):
                    name = f"train/{name}"
                self.writer.add_scalar(name, record.value, record.step)
            elif record.kind == "val_step" and self.log_validation:
                if (
                    self.log_validation_frequency != "step"
                    or record.step % self.log_frequency
                ):
                    continue
                name = record.tag
                if self.metric_prefix and not name.startswith("val/"):
                    name = f"val/{name}"
                self.writer.add_scalar(name, record.value, record.step)
            elif record.kind == "train_epoch" and self.log_train:
                for name, value in record.payload.get("metrics", {}).items():
                    if self.metric_prefix and not name.startswith("train_epoch/"):
                        name = f"train_epoch/{name}"
                    self.writer.add_scalar(name, value, record.step)
            elif record.kind == "val_epoch" and self.log_validation:
                if self.log_validation_frequency != "epoch":
                    continue
                for name, value in record.payload.get("metrics", {}).items():
                    if self.metric_prefix and not name.startswith("val/"):
                        name = f"val/{name}"
                    self.writer.add_scalar(name, value, record.step)
            else:
                continue
            self._maybe_flush()

    def teardown(self, trainer, core_module, stage: str):
        """清理TensorBoard writer"""
        if self.writer:
            with contextlib.suppress(Exception):
                self.writer.close()
            self.writer = None
        self._enabled = False

    def on_train_start(self, trainer, core_module):
        """训练开始时记录超参数"""
        if not self.log_train or not self.writer:
            return

        # 收集超参数
        hparams = self._collect_hyperparams(trainer, core_module)
        if hparams:
            self._write_hparams(hparams)
            self.hparams_cache.update(hparams)

    def on_train_batch_end(self, *args, **kwargs):
        """已退役: 由总线消费者 _consume 导出."""

    def on_train_epoch_end(self, *args, **kwargs):
        """已退役: 由总线消费者 _consume 导出."""

    def on_validation_batch_end(self, *args, **kwargs):
        """已退役: 由总线消费者 _consume 导出."""

    def on_validation_epoch_end(self, *args, **kwargs):
        """已退役: 由总线消费者 _consume 导出."""

    def _collect_hyperparams(self, trainer, core_module) -> Dict[str, Any]:
        """收集超参数信息"""
        hparams = {}

        # 从trainer收集参数
        if hasattr(trainer, "max_epochs"):
            hparams["trainer/max_epochs"] = trainer.max_epochs
        if hasattr(trainer, "learning_rate"):
            hparams["trainer/learning_rate"] = trainer.learning_rate
        if hasattr(trainer, "batch_size"):
            hparams["trainer/batch_size"] = trainer.batch_size

        # 从数据加载器收集参数
        if hasattr(trainer, "_train_dataloader") and trainer._train_dataloader:
            train_loader = trainer._train_dataloader
            if hasattr(train_loader, "batch_size"):
                hparams["dataset/train_batch_size"] = train_loader.batch_size
            if hasattr(train_loader, "__len__"):
                hparams["dataset/train_steps_per_epoch"] = len(train_loader)

        if hasattr(trainer, "_val_dataloader") and trainer._val_dataloader:
            val_loader = trainer._val_dataloader
            if hasattr(val_loader, "batch_size"):
                hparams["dataset/val_batch_size"] = val_loader.batch_size

        # 从模型收集参数
        if hasattr(core_module, "parameters"):
            total_params = sum(p.numel() for p in core_module.parameters())
            trainable_params = sum(
                p.numel() for p in core_module.parameters() if p.requires_grad
            )
            hparams["model/total_parameters"] = total_params
            hparams["model/trainable_parameters"] = trainable_params

        return hparams

    def _maybe_flush(self):
        """根据需要刷新数据到磁盘"""
        if (
            self.writer
            and (self.train_step - self.last_flush_step) >= self.flush_frequency
        ):
            self.writer.flush()
            self.last_flush_step = self.train_step

    def get_train_step(self) -> int:
        """获取当前训练步数"""
        return self.train_step

    def get_validation_step(self) -> int:
        """获取当前验证步数"""
        return self.val_step

    def reset_counters(self):
        """重置步数计数器"""
        self.train_step = 0
        self.val_step = 0
        self.train_batch_count = 0
        self.val_batch_count = 0
        self.last_flush_step = 0

    def _write_hparams(self, hparams: Dict[str, Any]) -> None:
        """有 tensorboard 走 add_hparams; 原生回退写为 hparams/ 标量 (数据不丢)."""
        if self.writer is None:
            return
        if hasattr(self.writer, "add_hparams"):
            self.writer.add_hparams(hparams, {})
            return
        for name, value in hparams.items():
            if isinstance(value, (int, float)):
                self.writer.add_scalar(f"hparams/{name}", float(value), 0)

    def log_hyperparams(self, hparams: Dict[str, Any]):
        """手动记录超参数"""
        if self.writer:
            self._write_hparams(hparams)
            self.hparams_cache.update(hparams)

    def log_text(self, text: str, step: Optional[int] = None):
        """记录文本信息 (原生回退不支持, 静默跳过)"""
        if self.writer and hasattr(self.writer, "add_text"):
            step = step or self.train_step
            self.writer.add_text("logs", text, step)

    def log_graph(self, model, input_to_model=None):
        """记录模型图 (原生回退不支持, 静默跳过)"""
        if self.writer and hasattr(self.writer, "add_graph"):
            try:
                self.writer.add_graph(model, input_to_model)
            except Exception as e:
                print(f"警告: 无法记录模型图: {e}")
