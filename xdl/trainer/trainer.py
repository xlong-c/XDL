"""
训练器 - 简化版(删除加速器相关逻辑)

参考 PyTorch Lightning 设计理念

此文件整合了所有训练器相关的类和功能
"""

import logging
import math
from contextlib import nullcontext
from dataclasses import asdict, fields, is_dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Union, cast

import torch

# Accelerate 支持
from accelerate import Accelerator
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from xdl.callbacks import Callback
from xdl.callbacks.callback_list import CallbackList
from xdl.callbacks.console_callback import ConsoleCallback
from xdl.callbacks.model_checkpoint import ModelCheckpoint
from xdl.callbacks.tensorboard_callback import TensorBoardCallback

# 导入新的独立回调类
from xdl.callbacks.tqdm_callback import TqdmCallback

# 导入拆分后的模块
from xdl.trainer.trainer_state import TrainerState
from xdl.config.accelerate_config import FSDPConfig, build_fsdp_plugin
from xdl.errors import TrainingError
from xdl.utils.memory import global_grad_norm
from xdl.utils.tools import get_auto_device

from .core_model import CoreModel
from .control import TrainerControl

logger = logging.getLogger(__name__)


def _is_finite(value: Any) -> bool:
    """把值转成 float 并判断是否有限; 无法转换时按有限处理."""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return True
    return math.isfinite(numeric)


class _GradientClipOptimizer:
    """在 ``optimizer.step()`` 真正执行前按 Trainer 配置裁剪梯度的代理.

    手动优化模式下用户代码会直接调用 ``optimizer.step()``, 无法在训练循环
    里可靠拦截; 通过代理包装让 ``Trainer(grad_clip_max_norm=...)`` 真正生效.
    Accelerate 的梯度累积状态下只在 ``sync_gradients`` 为真时裁剪.
    """

    def __init__(self, optimizer: Any, trainer: "Trainer") -> None:
        object.__setattr__(self, "_clip_optimizer", optimizer)
        object.__setattr__(self, "_clip_trainer", trainer)

    def step(self, *args: Any, **kwargs: Any) -> Any:
        trainer = self._clip_trainer
        if trainer.grad_clip_max_norm is not None:
            accelerator = trainer.accelerator
            sync_gradients = (
                getattr(accelerator, "sync_gradients", True)
                if accelerator is not None
                else True
            )
            if sync_gradients:
                trainer._clip_optimizer_gradients(self._clip_optimizer)
        return self._clip_optimizer.step(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_clip_optimizer"), name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(object.__getattribute__(self, "_clip_optimizer"), name, value)

    def __repr__(self) -> str:
        return f"_GradientClipOptimizer({self._clip_optimizer!r})"


class Trainer:
    """
    训练器 - 简化版

    Args:
        max_epochs: 最大训练轮数
        device: 使用的设备 ('auto', 'cpu', 'cuda', 'cuda:0', 'xpu', 'xpu:0' 等);
            为 None 或 'auto' 时按 CUDA -> XPU -> CPU 自动选择.
            使用 Accelerate 时遵循 Accelerate 配置.
        precision: 混合精度训练 (None, '16', 'bf16', '32')
        gradient_accumulation_steps: 梯度累积步数
        grad_clip_max_norm: 梯度裁剪最大范数
        grad_clip_norm_type: 梯度裁剪范数类型
        callbacks: 回调函数列表
        accelerate_config: Accelerate 配置
        fsdp: FSDP 版本 (None, 1, 或 2), 也可以传配置 dict / FSDPConfig /
            FullyShardedDataParallelPlugin 实例
        nan_monitor: 训练循环内置 NaN/Inf 指标与梯度监控
        nan_patience: 连续出现 NaN/Inf 的步数达到该值时中止训练
        fail_on_callback_error: 每个 epoch 结束时若存在回调失败则抛 TrainingError
        resume_from_checkpoint: 默认恢复的 checkpoint 目录, fit() 未显式传入时使用
    """

    def __init__(
        self,
        max_epochs: int = 10,
        device: Optional[str] = None,  # auto, cuda, xpu, cpu
        precision: Optional[str] = None,
        gradient_accumulation_steps: int = 1,
        grad_clip_max_norm: Optional[float] = None,
        grad_clip_norm_type: float = 2.0,
        callbacks: Optional[List[Callback]] = None,
        # Accelerate 配置
        accelerate_config: Optional[Dict[str, Any]] = None,
        fsdp: Optional[Union[int, Dict[str, Any], FSDPConfig]] = None,
        nan_monitor: bool = True,
        nan_patience: int = 3,
        fail_on_callback_error: bool = False,
        resume_from_checkpoint: Optional[Union[str, Path]] = None,
    ):
        # 训练参数
        self.max_epochs = max_epochs
        self.gradient_accumulation_steps = max(1, int(gradient_accumulation_steps or 1))
        self.grad_clip_max_norm = grad_clip_max_norm
        self.grad_clip_norm_type = grad_clip_norm_type

        # 设备和精度
        self.device_spec = device  # Store the device specification
        self.precision = precision

        # Accelerate 配置
        self.accelerate_config = accelerate_config
        self.fsdp = fsdp

        # 数值稳定性
        self.nan_monitor = bool(nan_monitor)
        self.nan_patience = max(1, int(nan_patience))
        self.fail_on_callback_error = bool(fail_on_callback_error)
        self._nan_steps = 0

        # Type hint for accelerator - will be set during setup
        self._accelerator: Optional[Accelerator] = None

        # 核心组件
        # 训练状态管理
        self.state = TrainerState()
        self.state.max_epochs = max_epochs

        # 模型和数据
        self._model: Optional[CoreModel] = None
        self._train_dataloader: Optional[DataLoader] = None
        self._val_dataloader: Optional[DataLoader] = None
        self._test_dataloader: Optional[DataLoader] = None
        self._inference_data: Optional[Any] = None
        self._prepared_val_loader: Optional[Any] = None
        self.resume_from_checkpoint = resume_from_checkpoint

        # 回调管理器
        self.callback_list = CallbackList(callbacks)

        # 梯度累积步数计数器
        self._accumulated_batches = 0

        # 设备引用
        self._device = (
            None if self._should_use_accelerate() else self._get_device_from_spec()
        )
        self._is_setup = False
        self._test_loader_prepared = False

        # 性能诊断 (由 DiagnosticsCallback 在 on_train_start 安装)
        self._diag_enabled: bool = False
        self._phase_timer: Optional[Any] = None
        self._diag_counters: Optional[Any] = None

        # 外部运行控制 (例如 dashboard worker)
        self._control: Optional[TrainerControl] = None

    def _should_use_accelerate(self) -> bool:
        """判断当前配置是否需要走 Accelerate 路径."""
        return (
            self.accelerate_config is not None
            or self.precision is not None
            or self.fsdp is not None
        )

    @classmethod
    def from_setup(cls, setup) -> "Trainer":
        """从 TrainSetup 创建 Trainer 并自动配置日志/检查点.

        读取 `setup.trainer` / `setup.runtime` / `setup.logging` /
        `setup.checkpoint` 等结构化配置; `setup.accelerate` 转换为
        Accelerator 关键字参数.

        Args:
            setup: setup_from_yaml() 返回的 TrainSetup 对象.

        Returns:
            Trainer: 已配置好回调(日志,检查点,进度条)的训练器实例.

        Example:
            >>> setup = setup_from_yaml('config/vgg_cifar100.yaml')
            >>> model = setup.create_model()
            >>> trainer = Trainer.from_setup(setup)
            >>> trainer.fit(model, setup.train_loader, setup.val_loader)
        """
        trainer_cfg = setup.trainer
        runtime_cfg = setup.runtime
        trainer = cls(
            max_epochs=trainer_cfg.max_epochs,
            device=runtime_cfg.device,
            precision=(
                None
                if trainer_cfg.precision in (None, "", "32", "fp32", "float32")
                else trainer_cfg.precision
            ),
            gradient_accumulation_steps=trainer_cfg.gradient_accumulation_steps,
            grad_clip_max_norm=trainer_cfg.grad_clip_max_norm,
            grad_clip_norm_type=trainer_cfg.grad_clip_norm_type,
            callbacks=list(setup.callbacks),
            accelerate_config=(
                asdict(setup.accelerate) if setup.accelerate is not None else None
            ),
            fsdp=trainer_cfg.fsdp,
            nan_monitor=trainer_cfg.nan_monitor,
            nan_patience=trainer_cfg.nan_patience,
            fail_on_callback_error=trainer_cfg.fail_on_callback_error,
            resume_from_checkpoint=trainer_cfg.resume_from_checkpoint,
        )

        log_cfg = setup.logging
        ckpt_cfg = setup.checkpoint

        trainer.setup_logger(
            experiment_name=runtime_cfg.experiment_name,
            log_dir=log_cfg.log_dir,
            checkpoint_dir=ckpt_cfg.dirpath or "./others/checkpoints",
            monitor=ckpt_cfg.monitor,
            mode=ckpt_cfg.mode,
            save_top_k=ckpt_cfg.save_top_k,
            every_n_epochs=ckpt_cfg.every_n_epochs,
            enable_tensorboard=log_cfg.enable_tensorboard,
            enable_console=log_cfg.enable_console,
            enable_checkpoint=ckpt_cfg is not None,
        )

        diagnostics_cfg = getattr(setup, "diagnostics", None)
        if diagnostics_cfg is not None and bool(
            getattr(diagnostics_cfg, "enabled", False)
        ):
            from xdl.callbacks.diagnostics_callback import DiagnosticsCallback

            report_dir = getattr(diagnostics_cfg, "report_dir", "logs/diagnostics")
            if report_dir == "logs/diagnostics":
                report_dir = str(Path(log_cfg.log_dir) / "diagnostics")
            trainer.callback_list.add_callback(
                DiagnosticsCallback(
                    report_dir=report_dir,
                    sample_interval_s=getattr(
                        diagnostics_cfg, "sample_interval_s", 0.5
                    ),
                    deep_dive=getattr(diagnostics_cfg, "deep_dive", True),
                    max_deep_dives=getattr(diagnostics_cfg, "max_deep_dives", 1),
                )
            )

        return trainer

    def _get_device_from_spec(self) -> torch.device:
        """根据 device_spec 选择设备 - 直接使用用户提供的设备规格, 让PyTorch处理错误"""
        if self.device_spec is None or str(self.device_spec).strip().lower() == "auto":
            return get_auto_device()
        # 如果用户指定了具体设备, 直接使用, 让PyTorch处理错误
        return torch.device(self.device_spec)

    def setup_logger(
        self,
        experiment_name: str = "experiment",
        log_dir: str = "./others/logs",
        checkpoint_dir: str = "./others/checkpoints",
        monitor: Optional[str] = "val_loss",
        mode: str = "min",
        save_top_k: int = 1,
        log_every_n_steps: int = 50,
        every_n_epochs: int = 1,
        enable_tensorboard: bool = True,
        enable_checkpoint: bool = True,
        enable_tqdm: bool = True,
        enable_console: bool = False,
        enable_total_progress: bool = False,
        tqdm_metric_keys: Optional[List[str]] = None,
        console_log_frequency: Optional[int] = None,
        tensorboard_log_frequency: int = 1,
        save_last: bool = True,
    ):
        """
        快速配置常用回调函数(日志,检查点,进度条等)
        """
        # 添加TqdmCallback(进度条管理)
        if enable_tqdm:
            self.callback_list.add_callback(
                TqdmCallback(
                    log_frequency=log_every_n_steps,
                    show_metrics=True,
                    metric_keys=tqdm_metric_keys,
                    leave=True,
                    total_progress=enable_total_progress,
                )
            )

        # 添加ConsoleCallback(控制台日志记录)
        if enable_console:
            self.callback_list.add_callback(
                ConsoleCallback(
                    log_frequency=console_log_frequency
                    if console_log_frequency is not None
                    else log_every_n_steps,
                    log_train=True,
                    log_validation=True,
                    log_validation_frequency="epoch",
                )
            )

        # 添加TensorBoardCallback(TensorBoard日志记录)
        if enable_tensorboard:
            self.callback_list.add_callback(
                TensorBoardCallback(
                    experiment_name=experiment_name,
                    log_dir=log_dir,
                    log_frequency=tensorboard_log_frequency,
                    log_train=True,
                    log_validation=True,
                    log_validation_frequency="epoch",
                )
            )

        # 添加ModelCheckpoint(检查点保存)
        if enable_checkpoint:
            self.callback_list.add_callback(
                ModelCheckpoint(
                    dirpath=checkpoint_dir,
                    monitor=monitor,
                    mode=mode,
                    save_top_k=save_top_k,
                    every_n_epochs=every_n_epochs,
                    save_last=save_last,
                )
            )

    @property
    def steps_per_epoch(self) -> int:
        """获取每轮训练的步数(支持虚拟epoch)"""
        if (
            hasattr(self, "_virtual_steps_per_epoch")
            and self._virtual_steps_per_epoch is not None
        ):
            return self._virtual_steps_per_epoch
        return len(self._train_dataloader) if self._train_dataloader is not None else 0

    @property
    def device(self) -> torch.device:
        """获取当前设备"""
        if self._accelerator is not None:
            return self._accelerator.device
        if self._device:
            return self._device
        return torch.device("cpu")

    @property
    def accelerator(self):
        """获取 Accelerator 实例"""
        return self._accelerator

    @property
    def global_step(self) -> int:
        """获取全局训练步数"""
        if self._model and hasattr(self._model, "_total_train_steps"):
            return self._model._total_train_steps
        return self.state.global_step if hasattr(self, "state") else 0

    @property
    def accumulation_steps(self) -> int:
        """获取当前梯度累积窗口大小"""
        return self.gradient_accumulation_steps

    @property
    def micro_step(self) -> int:
        """获取全局 micro-batch 训练步数"""
        return self.global_step

    @property
    def micro_step_in_accumulation(self) -> int:
        """获取当前累积窗口内的 1-based micro step"""
        if self.micro_step <= 0:
            return 0
        return ((self.micro_step - 1) % self.accumulation_steps) + 1

    @property
    def optimizer_step(self) -> int:
        """获取按完整累积窗口推导出的优化器更新计数"""
        return self.micro_step // self.accumulation_steps

    @property
    def is_accumulation_start(self) -> bool:
        """当前 micro step 是否为一个累积窗口的起点"""
        return self.micro_step > 0 and self.micro_step_in_accumulation == 1

    @property
    def is_accumulation_boundary(self) -> bool:
        """当前 micro step 是否到达完整累积窗口边界"""
        return self.micro_step > 0 and self.micro_step % self.accumulation_steps == 0

    @property
    def should_optimizer_step(self) -> bool:
        """是否应在当前 micro step 执行 optimizer.step()"""
        return self.is_accumulation_boundary

    @property
    def total_train_steps(self) -> int:
        """获取计划的全局总微步数 (max_epochs * steps_per_epoch)."""
        if getattr(self, "_target_total_train_steps", None) is not None:
            return self._target_total_train_steps
        if self._train_dataloader is not None and hasattr(
            self._train_dataloader, "__len__"
        ):
            return len(self._train_dataloader) * self.max_epochs
        return 1000

    @property
    def total_optimizer_steps(self) -> int:
        """获取计划的优化器总更新步数 (考虑梯度累积: micro_steps // accumulation_steps)."""
        accum = max(1, int(self.gradient_accumulation_steps or 1))
        return max(1, self.total_train_steps // accum)

    @property
    def estimated_stepping_batches(self) -> int:
        """向后兼容 PyTorch Lightning 命名的优化器总步数属性."""
        return self.total_optimizer_steps

    def attach_model(self, model: CoreModel) -> None:
        """提前挂载模型并同步累积步数配置 (供外部在 fit 之前调用 setup 时使用)."""
        self._model = model
        self._assign_model_attribute("trainer", self)
        self._sync_gradient_accumulation_to_model(model)

    @property
    def current_epoch(self) -> int:
        """获取当前epoch"""
        if self._model and hasattr(self._model, "_current_epoch"):
            return self._model._current_epoch
        return self.state.current_epoch if hasattr(self, "state") else 0

    @property
    def control(self) -> Optional[TrainerControl]:
        """获取外部训练控制对象."""
        return self._control

    @property
    def should_stop(self) -> bool:
        """获取是否应该停止训练"""
        return self.state.should_stop if hasattr(self, "state") else False

    @should_stop.setter
    def should_stop(self, value: bool):
        """设置是否应该停止训练"""
        if hasattr(self, "state"):
            self.state.should_stop = value

    @property
    def callbacks(self) -> List[Callback]:
        """获取回调列表 - 向后兼容"""
        return self.callback_list.callbacks if hasattr(self, "callback_list") else []

    @property
    def checkpoint_callbacks(self) -> List[ModelCheckpoint]:
        """当前回调列表中的所有 ModelCheckpoint 实例."""
        return [cb for cb in self.callbacks if isinstance(cb, ModelCheckpoint)]

    @property
    def checkpoint_callback(self) -> Optional[ModelCheckpoint]:
        """第一个 ModelCheckpoint 实例 (不存在时为 None)."""
        callbacks = self.checkpoint_callbacks
        return callbacks[0] if callbacks else None

    @property
    def callback_metrics(self) -> Dict[str, float]:
        """获取当前指标字典 - 向后兼容"""
        if self._model:
            return self._model.current_metrics
        return {}

    def fit(
        self,
        model: CoreModel,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
        val_check_interval: Union[int, float] = 1.0,
        check_val_every_n_epoch: int = 1,
        inference_data: Optional[Any] = None,
        control: Optional[TrainerControl] = None,
        resume_from_checkpoint: Optional[Union[str, Path]] = None,
    ):
        """
        执行训练 - 支持 Accelerate

        Args:
            model: CoreComponent 实例(用户的模型)
            train_dataloader: 训练数据加载器
            val_dataloader: 标准验证数据加载器 (DataLoader)
            val_check_interval: 验证间隔.
            check_val_every_n_epoch: 每隔多少个 epoch 进行一次验证.
            inference_data: 推理采样数据(Prompt列表/字典等).
            control: 可选的线程安全训练控制对象.
            resume_from_checkpoint: 可选的 checkpoint 目录.
        """
        # 保存参数
        self._model = model
        self._train_dataloader = train_dataloader
        self._val_dataloader = val_dataloader
        self._inference_data = inference_data
        self._control = control

        # 立即回填 Trainer 到模型, 确保 setup/configure_optimizers 能通过 self.trainer 拿到实例
        self._assign_model_attribute("trainer", self)

        # 提前同步梯度累积配置到模型
        self._sync_gradient_accumulation_to_model(model)

        # 提前计算计划总步数与步数区间, 确保 configure_optimizers() 执行时
        # trainer.total_train_steps 与 total_optimizer_steps 已有准确值
        original_steps_per_epoch = (
            len(train_dataloader) if hasattr(train_dataloader, "__len__") else 1
        )
        val_step_interval = self._resolve_val_step_interval(
            val_check_interval,
            original_steps_per_epoch,
        )
        self._target_total_train_steps = self.max_epochs * original_steps_per_epoch

        # 如果验证间隔不是原始的 epoch 长度, 则启用虚拟 epoch 模式
        if val_step_interval != original_steps_per_epoch:
            total_steps = self._target_total_train_steps
            self.max_epochs = math.ceil(total_steps / val_step_interval)
            self._virtual_steps_per_epoch = val_step_interval
            self.state.max_epochs = self.max_epochs
        else:
            self._virtual_steps_per_epoch = None

        # 阶段1-3:设置 - 提前执行 setup 以确定设备
        if hasattr(model, "setup"):
            model.setup("fit")
        self._setup()

        # 打印使用的设备和已启用的回调
        if self.is_main_process():
            precision_str = self.precision if self.precision else "32 (default)"
            print(f"\n[Trainer] 使用设备: {self.device}")
            print(f"[Trainer] 数据精度: {precision_str}")
            callback_names = [type(cb).__name__ for cb in self.callbacks]
            if callback_names:
                print(f"[Trainer] 已启用的回调: {', '.join(callback_names)}")
            else:
                print("[Trainer] 未启用任何回调")

        # 设置模型的 Accelerate 配置
        if self._accelerator:
            model._accelerator = self._accelerator

        if resume_from_checkpoint is None:
            resume_from_checkpoint = self.resume_from_checkpoint
        if resume_from_checkpoint is not None:
            self.load_checkpoint(
                model,
                resume_from_checkpoint,
                map_location="cpu",
            )

        # 执行回调的 setup
        self.callback_list.setup(trainer=self, core_module=model, stage="fit")
        model.record_bus.start()
        self.callback_list.fit_start(trainer=self, core_module=model)

        # 阶段4:训练开始
        self.callback_list.train_start(trainer=self, core_module=model)
        model.on_train_start()

        # 创建持久化训练数据迭代器
        def _infinite_loader(loader):
            while True:
                yield from loader

        self._train_iterator = _infinite_loader(self._train_dataloader)

        # 对齐已恢复模型的 epoch、批次游标与步数.
        start_epoch = 1
        resume_batch = 0
        if hasattr(model, "current_epoch") and model.current_epoch > 0:
            start_epoch = model.current_epoch
            resume_batch = int(getattr(model, "_batch_in_epoch", 0))
            if resume_batch == 0 or resume_batch >= self.steps_per_epoch:
                start_epoch += 1
                resume_batch = 0
        setattr(model, "_resume_batch_in_epoch", resume_batch)
        self.state.global_step = self.global_step

        # 训练循环 (现在 epoch 指向的是虚拟 epoch)
        for epoch in range(start_epoch, self.max_epochs + 1):
            if (
                self.state.should_stop
                or self.state.global_step >= self._target_total_train_steps
            ):
                break

            self.state.epoch_start(epoch)
            self._notify_set_epoch(self._train_dataloader, max(0, epoch - 1))

            # 训练一个虚拟 epoch
            self._train_epoch()
            if self.is_main_process():
                self.callback_list.report_epoch_errors()
            if self.fail_on_callback_error:
                self.callback_list.raise_errors()

            # 验证或推理采样
            if (
                not self.state.should_stop
                and (
                    self._val_dataloader is not None or self._inference_data is not None
                )
                and epoch % check_val_every_n_epoch == 0
            ):
                self._validate_epoch()

            # 早停检查
            if self.state.should_stop:
                break

        # 训练结束
        self.callback_list.train_end(trainer=self, core_module=model)
        if self.is_main_process():
            self.callback_list.report_epoch_errors()
        model.on_train_end()
        for ckpt_cb in self.checkpoint_callbacks:
            ckpt_cb.sync_last_callback_states(self, model)
        if self._accelerator:
            self._accelerator.end_training()
        self.callback_list.fit_end(trainer=self, core_module=model)
        model.materialize_logs()
        model.record_bus.stop()
        self.callback_list.teardown(trainer=self, core_module=model, stage="fit")
        if self._control is not None:
            self._control.mark_finished()

    def _sync_control_state(self, control: TrainerControl) -> None:
        """Synchronize dashboard control commands across distributed ranks."""
        distributed = torch.distributed
        if not distributed.is_available() or not distributed.is_initialized():
            return

        state = [control.snapshot() if self.is_main_process() else None]
        distributed.broadcast_object_list(state, src=0)
        snapshot = state[0]
        if not isinstance(snapshot, dict):
            raise TrainingError("分布式训练控制状态同步失败")
        control.apply_snapshot(snapshot)

    @staticmethod
    def _resolve_val_step_interval(
        val_check_interval: Union[int, float],
        original_steps_per_epoch: int,
    ) -> int:
        if original_steps_per_epoch <= 0:
            raise ValueError("train_dataloader must contain at least one batch")
        if isinstance(val_check_interval, bool):
            raise TypeError(
                "val_check_interval must be an int >= 1 or a float in (0, 1]"
            )
        if isinstance(val_check_interval, int):
            if val_check_interval < 1:
                raise ValueError("integer val_check_interval must be >= 1")
            return val_check_interval
        if isinstance(val_check_interval, float):
            if not 0.0 < val_check_interval <= 1.0:
                raise ValueError("float val_check_interval must be in (0, 1]")
            return max(1, math.ceil(original_steps_per_epoch * val_check_interval))
        raise TypeError("val_check_interval must be an int >= 1 or a float in (0, 1]")

    def _train_epoch(self) -> Dict[str, Any]:
        """训练一个 (虚拟) epoch"""
        model = self._model
        if model is None or self._train_dataloader is None:
            return {}

        if self._control is not None and not self._control.wait_if_paused():
            self.should_stop = True
            return {}

        # 设置模式和钩子
        model.train()
        model.on_epoch_start()
        self.callback_list.epoch_start(trainer=self, core_module=model)
        resume_batch = int(getattr(model, "_resume_batch_in_epoch", 0))
        if resume_batch:
            model._current_epoch -= 1
        model.on_train_epoch_start()

        num_steps = self.steps_per_epoch - resume_batch
        remaining_steps = self._target_total_train_steps - self.state.global_step
        num_steps = min(num_steps, remaining_steps)
        if resume_batch:
            for _ in range(resume_batch):
                next(self._train_iterator)
            setattr(model, "_resume_batch_in_epoch", 0)

        completed_batches = 0
        for step in range(resume_batch, resume_batch + num_steps):
            if self._diag_enabled and self._phase_timer is not None:
                self._phase_timer.mark("step_begin")
            batch = next(self._train_iterator)
            if self._diag_enabled and self._phase_timer is not None:
                self._phase_timer.mark("data_ready")

            # 更新全局步数
            self.state.global_step += 1
            completed_batches += 1
            model._batch_in_epoch = resume_batch + completed_batches

            model.on_train_step_start()
            model.on_train_batch_start()
            # 回调可返回替换 batch (如 RolloutCallback 注入 RolloutBatch)
            batch = self.callback_list.train_batch_start(
                trainer=self, core_module=model, batch=batch, batch_idx=step
            )

            batch = self._transfer_to_device(batch)
            if self._diag_enabled and self._phase_timer is not None:
                self._phase_timer.mark("h2d_done")

            # 执行训练 (激活卸载由 ActivationOffloadCallback 包住训练步)
            try:
                if self._accelerator:
                    with self._accelerator.accumulate(), self._autocast_context():
                        model.training_step(batch, step)
                else:
                    with self._autocast_context():
                        model.training_step(batch, step)
            except Exception as exc:
                # 先给回调异常清理机会 (如激活卸载上下文退出), 再传播原异常.
                try:
                    self.callback_list.handle_exception(
                        trainer=self, core_module=model, exception=exc
                    )
                except Exception as callback_exc:
                    logger.error("异常处理回调执行失败: %s", callback_exc)
                raise

            if self._diag_enabled and self._phase_timer is not None:
                self._phase_timer.mark("step_done")

            if self.nan_monitor:
                metric_bad = self._monitor_nan_values(model)
                grad_bad = False
                if model.should_optimizer_step:
                    grad_bad = self._monitor_nan_gradients(model)
                if metric_bad or grad_bad:
                    self._nan_steps += 1
                    if self._nan_steps >= self.nan_patience:
                        raise TrainingError(
                            f"训练在 global_step={self.state.global_step} 连续 "
                            f"{self.nan_patience} 步出现 NaN/Inf 指标或梯度"
                        )
                else:
                    self._nan_steps = 0

            if self._diag_enabled and self._phase_timer is not None:
                self._phase_timer.mark("nan_done")

            model.materialize_logs()
            model.on_train_batch_end()
            self.callback_list.train_batch_end(
                trainer=self, core_module=model, outputs={}, batch=batch, batch_idx=step
            )
            if self._control is not None:
                self._sync_control_state(self._control)
                if not self._control.wait_if_paused():
                    self.should_stop = True
                    break
            if self._diag_enabled and self._phase_timer is not None:
                self._phase_timer.mark("batch_end")
                self._phase_timer.set_step(step, self.state.current_epoch)
                self._phase_timer.finish_step(step, self.state.current_epoch)

        # 获取平均指标并结束 epoch
        epoch_avg_metrics = (
            model._step_metrics.get_all_epoch_avg()
            if hasattr(model, "_step_metrics")
            else {}
        )
        if hasattr(model, "_step_metrics"):
            model._step_metrics.clear_epoch()

        model.materialize_logs()
        model.on_epoch_end()
        self.callback_list.epoch_end(trainer=self, core_module=model)
        if completed_batches + resume_batch >= self.steps_per_epoch:
            model._batch_in_epoch = 0

        return {
            "epoch": self.current_epoch,
            "steps": num_steps,
            "avg_metrics": epoch_avg_metrics,
        }

    @property
    def validation_configured(self) -> bool:
        """Whether this fit has a validation DataLoader."""
        return self._val_dataloader is not None

    def _validate_epoch(self) -> Dict[str, Any]:
        """验证周期 - 统一处理标准 DataLoader 验证和样本推理采样"""
        model = self._model
        if model is None:
            return {}

        # 只有在至少有一个数据源时才执行验证
        if self._val_dataloader is None and self._inference_data is None:
            return {}

        # 进入验证周期前对齐所有 rank, 避免主进程采样时其他 rank 提前进入
        # 下一个 epoch 的集合通信.
        self.wait_for_everyone()

        # 1. 钩子开始 (沿用标准验证钩子)
        model.eval()
        model.on_validation_start()
        self.callback_list.validation_start(trainer=self, core_module=model)
        model.on_validation_epoch_start()
        self.callback_list.validation_epoch_start(trainer=self, core_module=model)
        model.record_phase = "val"

        avg_metrics = {}

        # 2. 执行标准验证 (计算 Loss/Accuracy 等)
        if self._val_dataloader is not None:
            self._notify_set_epoch(
                self._val_dataloader, max(0, int(self.current_epoch) - 1)
            )
            with torch.no_grad(), self._autocast_context():
                for step, batch in enumerate(self._val_dataloader):
                    model.on_validation_step_start()
                    model.on_validation_batch_start()

                    batch = self._transfer_to_device(batch)

                    model.validation_step(batch, step)

                    model.materialize_logs()
                    model.on_validation_batch_end()
                    self.callback_list.validation_batch_end(
                        trainer=self,
                        core_module=model,
                        outputs={},
                        batch=batch,
                        batch_idx=step,
                    )

        # 3. 执行推理采样 (生成式模型生图/采样)
        #    FSDP 下参数分片, 前向必须所有 rank 一起做 all-gather; DDP 下采样
        #    中的集合通信也需要所有 rank 同步. 模型通过
        #    requires_collective_sampling 声明是否集体采样, 落盘仍由模型
        #    内部用 is_main_process() 控制.
        if self._inference_data is not None:
            collective = self._requires_collective_sampling(model)
            if collective or model.is_main_process():
                with torch.no_grad(), self._autocast_context():
                    processed_data = self._transfer_to_device(self._inference_data)
                    # 直接传入完整数据, 由模型自行决定如何处理(如 Batch 推理)
                    model.inference(processed_data)
            self.wait_for_everyone()

        # 4. 钩子结束: 指标先对回调可见, 回调全部结束后再 clear_epoch
        model.materialize_logs()
        if self._val_dataloader is not None and hasattr(model, "_step_metrics"):
            avg_metrics = model._step_metrics.get_all_epoch_avg()
            model._latest_val_metrics = dict(avg_metrics)

        try:
            self.wait_for_everyone()
            model.on_validation_epoch_end()
            self.callback_list.validation_epoch_end(
                trainer=self, core_module=model, outputs=avg_metrics
            )
            model.record_phase = "train"
            model.on_validation_end()
            self.callback_list.validation_end(
                trainer=self, core_module=model, outputs=avg_metrics
            )
        finally:
            model.record_phase = "train"
            if hasattr(model, "_step_metrics"):
                model._step_metrics.clear_epoch()

        return {"epoch": self.current_epoch, "avg_metrics": avg_metrics}

    def _autocast_context(self) -> Any:
        """返回与训练一致的混合精度上下文 (未启用 Accelerate 时为空操作)."""
        if self._accelerator is not None and hasattr(self._accelerator, "autocast"):
            return self._accelerator.autocast()
        return nullcontext()

    @staticmethod
    def _notify_set_epoch(loader: Any, epoch: int) -> None:
        """若 sampler / batch_sampler / dataset 提供 set_epoch, 按 0-based epoch 调用."""
        if loader is None:
            return
        seen: set[int] = set()
        for target in (
            getattr(loader, "sampler", None),
            getattr(loader, "batch_sampler", None),
            getattr(loader, "dataset", None),
        ):
            if target is None or id(target) in seen:
                continue
            seen.add(id(target))
            set_epoch = getattr(target, "set_epoch", None)
            if callable(set_epoch):
                set_epoch(int(epoch))

    def wait_for_everyone(self) -> None:
        """阻塞当前进程直到所有 rank 都到达该点 (单进程时为空操作)."""
        if self._accelerator is not None and hasattr(
            self._accelerator, "wait_for_everyone"
        ):
            self._accelerator.wait_for_everyone()

    def _requires_collective_sampling(self, model: CoreModel) -> bool:
        """读取模型的集体采样声明; 支持属性或方法两种写法. 若处于 FSDP 模式则强制集体采样以防死锁."""
        if hasattr(model, "_is_fsdp_active") and model._is_fsdp_active():
            return True
        value = getattr(model, "requires_collective_sampling", False)
        if callable(value):
            value = value()
        return bool(value)

    def _monitor_nan_values(self, model: CoreModel) -> bool:
        """检查当前步指标是否有 NaN/Inf, 返回是否异常."""
        metrics = getattr(model, "current_metrics", {}) or {}
        if not metrics:
            return False
        bad = {name: value for name, value in metrics.items() if not _is_finite(value)}
        if not bad:
            return False
        logger.warning(
            "global_step=%d 出现 NaN/Inf 指标: %s",
            self.state.global_step,
            bad,
        )
        return True

    def _monitor_nan_gradients(self, model: CoreModel) -> bool:
        """在累积窗口边界检查全局梯度范数是否有限, 返回是否异常."""
        norm = global_grad_norm(model, accelerator=self._accelerator)
        if self._diag_counters is not None:
            self._diag_counters.grad_norm += 1
        if norm is None:
            return False
        try:
            value = float(norm.detach().cpu().item())
        except Exception:
            return False
        if _is_finite(value):
            return False
        logger.warning(
            "global_step=%d 梯度范数为 NaN/Inf (norm=%s)",
            self.state.global_step,
            value,
        )
        return True

    def _transfer_to_device(self, data: Any) -> Any:
        """辅助方法:将 batch/采样数据递归移动到当前设备"""
        if torch.is_tensor(data):
            return data.to(self.device)
        if isinstance(data, dict):
            converted = {k: self._transfer_to_device(v) for k, v in data.items()}
            if type(data) is dict:
                return converted
            try:
                return type(data)(converted)
            except TypeError:
                return converted
        if isinstance(data, list):
            return [self._transfer_to_device(v) for v in data]
        if isinstance(data, tuple):
            converted = tuple(self._transfer_to_device(v) for v in data)
            if hasattr(data, "_fields"):
                return type(data)(*converted)
            return converted
        if is_dataclass(data) and not isinstance(data, type):
            converted_fields = {
                field.name: self._transfer_to_device(getattr(data, field.name))
                for field in fields(data)
            }
            return replace(data, **converted_fields)
        return data

    def is_main_process(self) -> bool:
        """判断当前进程是否为主进程"""
        # 如果没有 accelerator, 说明是单机训练, 返回 True
        if self._accelerator is None:
            return True

        # 使用 accelerator 的 is_main_process 方法来判断
        if hasattr(self._accelerator, "is_main_process"):
            value = self._accelerator.is_main_process
            return value() if callable(value) else bool(value)

        # 检查其他可能的属性
        if hasattr(self._accelerator, "is_local_main_process"):
            return self._accelerator.is_local_main_process

        # 默认情况下, 认为是主进程
        return True

    def load_checkpoint(
        self,
        model: CoreModel,
        checkpoint_path: Union[str, Path],
        map_location: Union[str, torch.device] = "cpu",
        format: str = "pt",
    ) -> Dict[str, Any]:
        """加载模型 checkpoint, 并恢复 callback state."""
        self._model = model
        checkpoint = model.load_checkpoint(
            str(checkpoint_path),
            map_location=str(map_location),
            format=format,
        )
        callback_states = checkpoint.get("callback_states", {}) if checkpoint else {}
        if callback_states:
            self.callback_list.load_state(callback_states)
        self.callback_list.load_checkpoint(
            trainer=self,
            core_module=model,
            checkpoint=checkpoint,
        )
        # 同步恢复后的步数与 epoch 到 trainer state
        if hasattr(model, "global_step") and model.global_step is not None:
            self.state.global_step = model.global_step
        if hasattr(model, "current_epoch") and model.current_epoch is not None:
            self.state.current_epoch = model.current_epoch
        return checkpoint

    def _configure_optimizers(self):
        """从 model 获取优化器配置"""
        if self._model is None or not hasattr(self._model, "configure_optimizers"):
            return

        optimizers_return = self._model.configure_optimizers()
        # 使用 CoreComponent 的配置处理方法
        if hasattr(self._model, "_configure_optimizers_from_return"):
            self._model._configure_optimizers_from_return(optimizers_return)

        # 如果使用 Accelerate, 通过 Accelerator 准备优化器
        if (
            self._accelerator
            and self._model is not None
            and hasattr(self._model, "_optimizers")
            and self._model._optimizers
        ):
            self._model._optimizers = [
                self._accelerator.prepare_optimizer(_optimizer)
                for _optimizer in self._model.optimizers
            ]

            # 准备调度器
            if hasattr(self._model, "_schedules"):
                self._model._schedules = [
                    self._accelerator.prepare_scheduler(_scheduler)
                    for _scheduler in self._model.schedulers
                ]

        # Trainer 级梯度裁剪: 包装优化器, 让 grad_clip_max_norm 在每次
        # optimizer.step() 前真正生效 (手动优化模式下训练循环无法可靠拦截).
        if self.grad_clip_max_norm is not None and self._model is not None:
            self._model._optimizers = [
                cast(Optimizer, _GradientClipOptimizer(_optimizer, self))
                for _optimizer in self._model._optimizers
            ]

    def _clip_optimizer_gradients(self, optimizer: Any) -> None:
        """对单个优化器的参数组执行梯度裁剪."""
        max_norm = self.grad_clip_max_norm
        if max_norm is None:
            return
        parameters: List[torch.nn.Parameter] = []
        for group in getattr(optimizer, "param_groups", []) or []:
            parameters.extend(
                param
                for param in group.get("params", [])
                if isinstance(param, torch.nn.Parameter)
            )
        if not parameters:
            return
        # torch stub 把 norm_type 标成 int, 但运行时接受 float/inf.
        norm_type = cast(int, self.grad_clip_norm_type)
        if self._accelerator is not None:
            self._accelerator.clip_grad_norm_(
                parameters,
                max_norm,
                norm_type=norm_type,
            )
        else:
            torch.nn.utils.clip_grad_norm_(
                parameters,
                max_norm,
                norm_type=norm_type,
            )

    def _sync_gradient_accumulation_to_model(self, model: CoreModel) -> None:
        """同步 Trainer 的梯度累积配置到 CoreModel helper."""
        if hasattr(model, "_set_gradient_accumulation_steps"):
            model._set_gradient_accumulation_steps(self.gradient_accumulation_steps)

    def _configured_device_objects(self) -> Dict[str, Any]:
        """读取模型声明的额外设备迁移对象."""
        if self._model is None or not hasattr(self._model, "configure_device_objects"):
            return {}

        objects = self._model.configure_device_objects()
        if objects is None:
            return {}
        if not isinstance(objects, Mapping):
            raise TypeError("configure_device_objects() must return a mapping")
        return {
            str(name): value for name, value in objects.items() if value is not None
        }

    def _move_device_object(self, obj: Any) -> Any:
        """将非 accelerate.prepare 对象迁移到当前设备."""
        if hasattr(obj, "to"):
            moved = obj.to(self.device)
            return moved if moved is not None else obj
        return obj

    def _assign_model_attribute(self, name: str, value: Any) -> None:
        if self._model is not None:
            setattr(self._model, name, value)

    def _setup(self):
        """初始化设备和其他组件"""
        if getattr(self, "_is_setup", False):
            return

        # 如果指定了精度, Accelerate 配置或 FSDP, 则使用 Accelerate
        if self._should_use_accelerate():
            self._setup_accelerator()
        else:
            # 设置默认设备(不使用 Accelerate)
            self._setup_standard()

        if self._model is not None and hasattr(self._model, "on_after_device_setup"):
            self._model.on_after_device_setup()

        # 配置优化器
        self._configure_optimizers()
        self._is_setup = True

    def _setup_accelerator(self):
        """设置 Accelerate"""

        # 创建 Accelerator
        # 确保 accelerate_config 不为 None 并且是字典类型
        config = (
            self.accelerate_config.copy() if self.accelerate_config is not None else {}
        )

        # 处理 FSDP 配置
        if self.fsdp is not None:
            config["fsdp_plugin"] = build_fsdp_plugin(self.fsdp)
        elif isinstance(config.get("fsdp_plugin"), dict):
            # accelerate_config 里直接给 dict 时同样转成插件对象.
            config["fsdp_plugin"] = build_fsdp_plugin(dict(config["fsdp_plugin"]))

        # 如果 Trainer 初始化时指定了 precision, 覆盖 config 中的 mixed_precision
        if self.precision is not None:
            config["mixed_precision"] = self._normalize_precision()

        # 确保梯度累积步数同步注入 Accelerator, 避免分布式下每个 micro-step 触发 All-Reduce
        if (
            "gradient_accumulation_steps" not in config
            and self.gradient_accumulation_steps > 1
        ):
            config["gradient_accumulation_steps"] = self.gradient_accumulation_steps

        self._accelerator = Accelerator(**config)
        self._device = self._accelerator.device

        # 准备模型和数据
        prepare_list = []
        module_names = []
        extra_prepare_names = []
        extra_move_items = []
        unwrapped_names = set(self._unwrapped_module_names())

        # 添加模型(所有 nn.Module 属性)
        for name, value in self._model_modules().items():
            if name in unwrapped_names:
                # 冻结组件 (VAE/text encoder 等) 只做设备迁移,
                # 不进入 accelerator.prepare, 避免被 FSDP 分片.
                extra_move_items.append((name, value))
            else:
                prepare_list.append(value)
                module_names.append(name)

        for name, value in self._configured_device_objects().items():
            if isinstance(value, torch.nn.Module):
                prepare_list.append(value)
                extra_prepare_names.append(name)
            else:
                extra_move_items.append((name, value))

        # 添加数据加载器
        if self._train_dataloader is not None:
            prepare_list.append(self._train_dataloader)
        if self._val_dataloader is not None:
            prepare_list.append(self._val_dataloader)
        if self._test_dataloader is not None:
            prepare_list.append(self._test_dataloader)

        # 使用 Accelerator 准备
        if prepare_list:
            prepared_items = self._accelerator.prepare(*prepare_list)

            # 重新分配准备好的对象
            idx = 0
            for name in module_names:
                if idx < len(prepared_items):
                    self._assign_model_attribute(name, prepared_items[idx])
                    idx += 1

            for name in extra_prepare_names:
                if idx < len(prepared_items):
                    self._assign_model_attribute(name, prepared_items[idx])
                    idx += 1

            if self._train_dataloader is not None and idx < len(prepared_items):
                self._train_dataloader = prepared_items[idx]
                idx += 1

            if self._val_dataloader is not None and idx < len(prepared_items):
                self._val_dataloader = prepared_items[idx]
                self._prepared_val_loader = self._val_dataloader
                idx += 1

            if self._test_dataloader is not None and idx < len(prepared_items):
                self._test_dataloader = prepared_items[idx]
                self._test_loader_prepared = True

        for name, value in extra_move_items:
            self._assign_model_attribute(name, self._move_device_object(value))

        # 设置模型的 accelerator 引用
        if self._accelerator and self._model:
            self._model._accelerator = self._accelerator

    def _normalize_precision(self) -> str:
        """归一化并校验 precision 参数, 非法值直接报错."""
        raw = str(self.precision).strip().lower()
        precision_map = {
            "16": "fp16",
            "fp16": "fp16",
            "bf16": "bf16",
            "32": "no",
            "fp32": "no",
            "float32": "no",
            "no": "no",
            "fp8": "fp8",
        }
        if raw not in precision_map:
            raise TrainingError(
                f"不支持的 precision: {self.precision!r}; "
                "支持 16/fp16/bf16/32/fp32/no/fp8"
            )
        return precision_map[raw]

    def _unwrapped_module_names(self) -> List[str]:
        """读取模型声明的不需要 prepare 的模块属性名."""
        if self._model is None or not hasattr(
            self._model, "configure_unwrapped_modules"
        ):
            return []
        try:
            names = self._model.configure_unwrapped_modules()
        except TypeError:
            names = []
        if names is None:
            return []
        if not isinstance(names, (list, tuple, set)):
            raise TypeError("configure_unwrapped_modules() 必须返回属性名列表")
        return [str(name) for name in names]

    def _setup_standard(self):
        """标准设置(不使用 Accelerate)"""
        # 准备 model 和 dataloaders
        prepare_list = []

        # 添加模型(所有 nn.Module 属性)
        for value in self._model_modules().values():
            prepare_list.append(value)
            # 设置 device
            value.to(self._device)

        for name, value in self._configured_device_objects().items():
            moved = self._move_device_object(value)
            self._assign_model_attribute(name, moved)

        # 添加 dataloaders
        if self._train_dataloader is not None:
            prepare_list.append(self._train_dataloader)
        if self._val_dataloader is not None:
            prepare_list.append(self._val_dataloader)

        # 使用简单的设备分配
        for item in prepare_list:
            if hasattr(item, "to"):
                item.to(self._device)

    def _model_modules(self) -> Dict[str, torch.nn.Module]:
        """Return registered and explicitly unregistered module attributes."""

        if self._model is None:
            return {}
        modules = dict(self._model.named_children())
        for name, value in self._model.__dict__.items():
            if isinstance(value, torch.nn.Module) and name not in modules:
                modules[name] = value
        return modules

    def validate(
        self,
        model: CoreModel,
        val_dataloader: Optional[DataLoader],
        *,
        inference_data: Optional[Any] = None,
        ckpt_path: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """公开验证入口, 托管 setup, 权重/checkpoint 恢复, record_bus 与回调生命周期.

        Args:
            model: CoreModel 实例 (需实现 validation_step, 或仅使用 inference_data).
            val_dataloader: 验证 DataLoader; 仅做推理采样时可传 None.
            inference_data: 可选推理采样数据, 走 model.inference().
            ckpt_path: 可选 checkpoint 目录, 加载模型/优化器状态及回调状态.

        Returns:
            包含 ``epoch`` 与 ``avg_metrics`` 的字典; 验证回调结束时同样可读到
            ``core_module.epoch_avg`` / ``outputs`` 中的本轮验证均值.
        """
        if val_dataloader is None and inference_data is None:
            raise TrainingError("validate 需要 val_dataloader 或 inference_data")

        self._model = model
        self._val_dataloader = val_dataloader
        self._inference_data = inference_data
        self._assign_model_attribute("trainer", self)
        self._sync_gradient_accumulation_to_model(model)

        if hasattr(model, "setup"):
            model.setup("validate")
        self._setup()

        if (
            self._accelerator is not None
            and self._val_dataloader is not None
            and self._val_dataloader is not self._prepared_val_loader
        ):
            self._val_dataloader = self._accelerator.prepare(self._val_dataloader)
            self._prepared_val_loader = self._val_dataloader

        if ckpt_path is not None:
            self.load_checkpoint(model, ckpt_path)

        was_training = bool(getattr(model, "training", False))
        result: Dict[str, Any] = {}
        self.callback_list.setup(trainer=self, core_module=model, stage="validate")
        model.record_bus.start()
        try:
            result = self._validate_epoch()
            self.state.validation_history.append(result)
            if self.fail_on_callback_error:
                self.callback_list.raise_errors()
        finally:
            model.materialize_logs()
            model.record_bus.stop()
            self.callback_list.teardown(
                trainer=self, core_module=model, stage="validate"
            )
            if was_training:
                model.train()
        return result

    def test(
        self,
        model: CoreModel,
        test_dataloader: DataLoader,
    ):
        """
        执行测试

        Args:
            model: CoreComponent 实例
            test_dataloader: 测试数据加载器
        """
        # 设置模型和数据
        self._model = model
        self._test_dataloader = test_dataloader
        self._assign_model_attribute("trainer", self)
        self._sync_gradient_accumulation_to_model(model)

        if hasattr(model, "setup"):
            model.setup("test")
        # 确保已 setup
        if not getattr(self, "_is_setup", False):
            self._setup()

        # 已 setup 过 (例如先 fit 再 test) 时, test loader 尚未经过
        # accelerator.prepare, 这里显式补齐, 避免分布式下每个 rank 跑全量.
        if (
            self._accelerator is not None
            and self._test_dataloader is not None
            and not self._test_loader_prepared
        ):
            self._test_dataloader = self._accelerator.prepare(self._test_dataloader)
            self._test_loader_prepared = True

        test_loader = self._test_dataloader
        if test_loader is None:
            raise TrainingError("test_dataloader is required")

        was_training = bool(getattr(model, "training", False))
        results = []
        self._notify_set_epoch(test_loader, 0)
        self.callback_list.setup(trainer=self, core_module=model, stage="test")
        model.record_bus.start()
        try:
            model.record_phase = "test"
            # 调用钩子
            self._model.on_test_start()
            self.callback_list.test_start(trainer=self, core_module=model)

            self.callback_list.test_epoch_start(trainer=self, core_module=model)
            self._model.on_test_epoch_start()

            # 设置为评估模式
            model.eval()

            with torch.no_grad(), self._autocast_context():
                for step, batch in enumerate(test_loader):
                    batch = self._transfer_to_device(batch)

                    model.on_test_step_start()
                    model.on_test_batch_start()
                    self.callback_list.test_batch_start(
                        trainer=self, core_module=model, batch=batch, batch_idx=step
                    )

                    # 执行测试步骤
                    model.test_step(batch, step)

                    model.materialize_logs()
                    # 调用批次结束钩子
                    model.on_test_batch_end()
                    self.callback_list.test_batch_end(
                        trainer=self,
                        core_module=model,
                        outputs={},
                        batch=batch,
                        batch_idx=step,
                    )

                    results.append(None)

            self.callback_list.test_epoch_end(trainer=self, core_module=model)
            self._model.on_test_epoch_end()

            self.callback_list.test_end(trainer=self, core_module=model)
            self._model.on_test_end()
        finally:
            model.record_phase = "train"
            model.materialize_logs()
            model.record_bus.stop()
            self.callback_list.teardown(trainer=self, core_module=model, stage="test")
            if was_training:
                model.train()

        return results
