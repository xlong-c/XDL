"""
WandB日志回调

负责将训练和验证过程中的指标记录到Weights & Biases
"""

from typing import Any, Dict, List, Optional

# 尝试导入WandB
try:
    import wandb  # type: ignore

    WANDB_AVAILABLE = True
except ImportError:
    wandb = None
    WANDB_AVAILABLE = False

from .base import Callback


class WandbCallback(Callback):
    """
    WandB日志回调

    功能:
    - 将训练和验证指标记录到WandB
    - 内置独立的步数记录器
    - 支持训练按步记录, 验证按epoch记录的策略
    - 自动处理项目初始化和配置
    """

    def __init__(
        self,
        project: Optional[str] = None,
        entity: Optional[str] = None,
        run_name: Optional[str] = None,
        tags: Optional[List[str]] = None,
        notes: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
        log_frequency: int = 1,
        log_train: bool = True,
        log_validation: bool = True,
        log_validation_frequency: str = "epoch",  # "epoch" 或 "step"
        upload_frequency: int = 50,
    ):
        """
        初始化WandB日志回调

        Args:
            project: WandB项目名称
            entity: WandB实体名称(用户名或团队名)
            run_name: 运行名称
            tags: 运行标签列表
            notes: 运行说明
            config: 运行配置字典
            log_frequency: 训练日志记录频率(每N个batch记录一次)
            log_train: 是否记录训练日志
            log_validation: 是否记录验证日志
            log_validation_frequency: 验证日志记录频率, "epoch"或"step"
            upload_frequency: 数据上传频率
        """
        super().__init__(priority=180)  # 中高优先级
        self.project = project
        self.entity = entity
        self.run_name = run_name
        self.tags = tags or []
        self.notes = notes
        self.config = config or {}
        self.log_frequency = log_frequency
        self.log_train = log_train
        self.log_validation = log_validation
        self.log_validation_frequency = log_validation_frequency
        self.upload_frequency = upload_frequency

        # 内置步数记录器
        self.train_step = 0
        self.val_step = 0
        self.train_batch_count = 0
        self.val_batch_count = 0

        # WandB运行实例
        self.run: Optional[Any] = None
        self.last_upload_step = 0
        self.metrics_buffer: List[Dict[str, Any]] = []

    def setup(self, trainer, core_module, stage: str):
        """初始化WandB运行"""

        # DDP 下只让主进程初始化 wandb run, 避免多 rank 各自开 run.
        if hasattr(trainer, "is_main_process") and not trainer.is_main_process():
            return

        if wandb is None:
            print("警告: WandB未安装, 跳过WandB日志记录")
            return

        if not self.project:
            print("警告: 未指定wandb项目名称, 跳过WandB日志记录")
            return

        # 初始化WandB运行
        try:
            self.run = wandb.init(
                project=self.project,
                entity=self.entity,
                name=self.run_name,
                tags=self.tags,
                notes=self.notes,
                config=self.config,
                reinit=True,
            )
            if self.run:
                print(f"WandB运行已初始化: {self.project}/{self.run.name}")
        except Exception as e:
            print(f"警告: WandB初始化失败: {e}")
            self.run = None
            return

        # 重置计数器
        self.train_step = 0
        self.val_step = 0
        self.train_batch_count = 0
        self.val_batch_count = 0
        self.last_upload_step = 0
        self.metrics_buffer.clear()

        # 导出适配器: 消费总线记录, 不再自行提取指标.
        bus = getattr(core_module, "record_bus", None)
        if bus is not None and self.run is not None:
            bus.subscribe(self._consume)

    def _consume(self, batch):
        """总线消费者: 缓冲记录并按 upload_frequency 上传 (非第一公民)."""
        if self.run is None:
            return
        for record in batch:
            if record.kind == "train_step" and self.log_train:
                if record.step % self.log_frequency:
                    continue
                self.metrics_buffer.append(
                    {
                        "metrics": {record.tag: record.value},
                        "step": record.step,
                        "prefix": "train/",
                    }
                )
            elif record.kind == "val_step" and self.log_validation:
                if (
                    self.log_validation_frequency != "step"
                    or record.step % self.log_frequency
                ):
                    continue
                self.metrics_buffer.append(
                    {
                        "metrics": {record.tag: record.value},
                        "step": record.step,
                        "prefix": "val/",
                    }
                )
            elif record.kind == "train_epoch" and self.log_train:
                self.metrics_buffer.append(
                    {
                        "metrics": {
                            f"train_epoch/{k}": v
                            for k, v in record.payload.get("metrics", {}).items()
                        },
                        "step": record.step,
                        "prefix": "",
                    }
                )
            elif record.kind == "val_epoch" and self.log_validation:
                if self.log_validation_frequency != "epoch":
                    continue
                self.metrics_buffer.append(
                    {
                        "metrics": {
                            f"val/{k}": v
                            for k, v in record.payload.get("metrics", {}).items()
                        },
                        "step": record.step,
                        "prefix": "",
                    }
                )
            else:
                continue
            if len(self.metrics_buffer) >= self.upload_frequency:
                self._flush_metrics_buffer()

    def teardown(self, trainer, core_module, stage: str):
        """清理WandB运行"""
        if self.run:
            # 上传剩余的缓冲指标
            self._flush_metrics_buffer()

            # 结束WandB运行
            try:
                self.run.finish()
                print("WandB运行已结束")
            except Exception as e:
                print(f"警告: WandB结束失败: {e}")

            self.run = None

    def on_train_start(self, trainer, core_module):
        """训练开始时记录超参数"""
        if not self.log_train or not self.run:
            return

        # 收集并更新超参数
        hparams = self._collect_hyperparams(trainer, core_module)
        if hparams:
            self.run.config.update(hparams)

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
            hparams["max_epochs"] = trainer.max_epochs
        if hasattr(trainer, "learning_rate"):
            hparams["learning_rate"] = trainer.learning_rate
        if hasattr(trainer, "batch_size"):
            hparams["batch_size"] = trainer.batch_size

        # 从数据加载器收集参数
        if hasattr(trainer, "_train_dataloader") and trainer._train_dataloader:
            train_loader = trainer._train_dataloader
            if hasattr(train_loader, "batch_size"):
                hparams["train_batch_size"] = train_loader.batch_size
            if hasattr(train_loader, "__len__"):
                hparams["train_steps_per_epoch"] = len(train_loader)

        if hasattr(trainer, "_val_dataloader") and trainer._val_dataloader:
            val_loader = trainer._val_dataloader
            if hasattr(val_loader, "batch_size"):
                hparams["val_batch_size"] = val_loader.batch_size

        # 从模型收集参数
        if hasattr(core_module, "parameters"):
            total_params = sum(p.numel() for p in core_module.parameters())
            trainable_params = sum(
                p.numel() for p in core_module.parameters() if p.requires_grad
            )
            hparams["total_parameters"] = total_params
            hparams["trainable_parameters"] = trainable_params

        return hparams

    def _flush_metrics_buffer(self):
        """上传缓冲区中的所有指标"""
        if not self.run or not self.metrics_buffer:
            return

        try:
            # 批量上传缓冲区中的指标
            for item in self.metrics_buffer:
                metrics = item["metrics"]
                step = item["step"]
                prefix = item["prefix"]

                # 添加前缀(如果需要)
                if prefix:
                    metrics = {f"{prefix}{k}": v for k, v in metrics.items()}

                self.run.log(metrics, step=step)

            # 清空缓冲区
            self.metrics_buffer.clear()
            self.last_upload_step = self.train_step

        except Exception as e:
            print(f"警告: WandB指标上传失败: {e}")

    def _maybe_upload(self):
        """根据需要上传指标"""
        if (self.train_step - self.last_upload_step) >= self.upload_frequency:
            self._flush_metrics_buffer()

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
        self.last_upload_step = 0
        self.metrics_buffer.clear()

    def log_text(self, text: str, step: Optional[int] = None):
        """记录文本信息"""
        if self.run:
            step = step or self.train_step
            self.run.log({"log_text": text}, step=step)

    def log_image(self, key: str, image, step: Optional[int] = None):
        """记录图像"""
        if self.run and wandb is not None:
            step = step or self.train_step
            self.run.log({key: wandb.Image(image)}, step=step)

    def log_table(self, key: str, table, step: Optional[int] = None):
        """记录表格"""
        if self.run:
            step = step or self.train_step
            self.run.log({key: table}, step=step)

    def log_config(self, config: Dict[str, Any]):
        """更新配置"""
        if self.run:
            self.run.config.update(config)
