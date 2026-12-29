"""
回调管理器模块
统一管理所有训练回调

参考 PyTorch Lightning 的 callback 管理机制, 提供错误隔离,执行统计和状态管理功能.
"""

import inspect
import logging
import time
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from xdl.errors import TrainingError

if TYPE_CHECKING:
    from xdl.callbacks import Callback
    from xdl.trainer.core_model import CoreModel
    from xdl.trainer.trainer import Trainer


class CallbackList:
    """回调管理器类

    参考 Lightning 设计, 统一管理所有训练回调, 提供:
    - 错误隔离和恢复机制
    - 回调执行统计和监控
    - 状态管理和持久化
    - 性能诊断和时间统计
    """

    def __init__(
        self,
        callbacks: Optional[List["Callback"]] = None,
        fast_fail: bool = False,
    ):
        """
        初始化回调管理器

        Args:
            callbacks: 初始回调列表, 可选
            fast_fail: 是否在回调失败时快速失败, 默认False(错误隔离模式)
        """
        self.callbacks: List[Callback] = []
        self._callback_metadata: Dict[Callback, Dict[str, Any]] = {}  # 存储回调元数据
        self.fast_fail = fast_fail

        # 执行统计和监控
        self._execution_stats: Dict[str, Dict[str, Any]] = {}  # 回调执行统计
        self._logger = logging.getLogger(__name__)

        # 错误处理
        self._error_count = 0
        self._max_errors = 100  # 最大错误记录数
        self._error_history: List[Dict[str, Any]] = []  # 错误历史记录
        self._reported_error_count = 0

        # 添加初始回调(如果提供)
        if callbacks:
            for callback in callbacks:
                self.add_callback(callback)

    def add_callback(
        self, callback: "Callback", priority: Optional[int] = None
    ) -> None:
        """添加回调

        Args:
            callback: 回调对象
            priority: 优先级, 数字越小优先级越高. 未指定时读取 callback.priority.
        """
        resolved_priority = (
            int(priority)
            if priority is not None
            else int(getattr(callback, "priority", 999))
        )
        self._callback_metadata[callback] = {
            "priority": resolved_priority,
            "name": callback.__class__.__name__,
        }
        self.callbacks.append(callback)
        self._sort_callbacks()

    def remove_callback(self, callback: "Callback") -> None:
        """移除回调

        Args:
            callback: 要移除的回调对象
        """
        if callback in self.callbacks:
            self.callbacks.remove(callback)
            del self._callback_metadata[callback]

    def _sort_callbacks(self):
        """按优先级排序回调"""
        self.callbacks.sort(
            key=lambda cb: self._callback_metadata.get(cb, {}).get("priority", 999)
        )

    def invoke_callbacks(
        self,
        hook_name: str,
        trainer: "Trainer",
        core_module: "CoreModel",
        **kwargs: Any,
    ) -> List[Any]:
        """统一调用回调, 支持错误隔离和性能监控

        Args:
            hook_name: 钩子名称
            trainer: 训练器实例
            core_module: 核心模块
            **kwargs: 额外参数

        Returns:
            List[Any]: 按回调优先级顺序收集的各回调返回值, 未返回值的回调
            对应位置为 None. 调用方按需消费 (如 train_batch_start 用它做
            batch 替换).

        Raises:
            RuntimeError: 当fast_fail=True且回调执行失败时
        """
        results: List[Any] = []
        for callback in self.callbacks:
            if not hasattr(callback, hook_name):
                continue

            callback_name = callback.__class__.__name__
            start_time = time.time()

            try:
                # 执行回调: 先按签名预过滤 kwargs, 只调用一次.
                # 回调体内抛出的 TypeError 不再被当作参数不匹配重试.
                method = getattr(callback, hook_name)
                result = method(
                    trainer, core_module, **self._filter_kwargs(method, kwargs)
                )
                results.append(result)

                # 记录执行统计
                execution_time = time.time() - start_time
                self._record_execution_stats(
                    callback_name, hook_name, execution_time, success=True
                )

            except Exception as e:
                # 记录执行统计
                execution_time = time.time() - start_time
                self._record_execution_stats(
                    callback_name, hook_name, execution_time, success=False, error=e
                )

                # 处理错误
                self._handle_callback_error(callback, hook_name, e)

                # 快速失败模式: 全局开关或回调自身声明 fast_fail
                callback_fast_fail = self.fast_fail or bool(
                    getattr(callback, "fast_fail", False)
                )
                if callback_fast_fail:
                    raise TrainingError(
                        f"Callback {callback_name}.{hook_name} failed in fast_fail mode: {e}"
                    ) from e

        return results

    @staticmethod
    def _filter_kwargs(method: Any, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """按回调签名过滤 kwargs.

        回调签名未声明且不接受 ``**kwargs`` 的键会被剔除, 以兼容窄签名
        回调; 签名无法解析时保持原样, 由调用方报错.
        """
        if not kwargs:
            return kwargs
        try:
            sig = inspect.signature(method)
        except (TypeError, ValueError):
            return kwargs
        if any(
            param.kind == inspect.Parameter.VAR_KEYWORD
            for param in sig.parameters.values()
        ):
            return kwargs
        return {key: value for key, value in kwargs.items() if key in sig.parameters}

    def _handle_callback_error(
        self, callback: "Callback", hook_name: str, error: Exception
    ) -> None:
        """处理回调错误

        Args:
            callback: 回调对象
            hook_name: 钩子名称
            error: 异常对象
        """
        callback_name = callback.__class__.__name__
        error_msg = f"[ERROR] Callback {callback_name}.{hook_name} failed: {error}"

        # 记录错误历史
        self._error_count += 1
        error_info: Dict[str, Any] = {
            "callback": callback_name,
            "hook": hook_name,
            "error": str(error),
            "timestamp": time.time(),
        }

        # 限制错误历史记录数量
        if len(self._error_history) >= self._max_errors:
            self._error_history.pop(0)
        self._error_history.append(error_info)

        # 记录日志
        self._logger.error(error_msg, exc_info=True)

        # 可选:控制台输出(保持向后兼容)
        print(error_msg)

    def save_state(self) -> Dict[str, Any]:
        """保存所有回调状态

        Returns:
            Dict[str, Any]: 回调状态字典
        """
        state = {}
        for callback in self.callbacks:
            if hasattr(callback, "state_dict"):
                state_key = getattr(callback, "state_key", callback.__class__.__name__)
                state[state_key] = callback.state_dict()
        return state

    def load_state(self, state: Dict[str, Any]):
        """加载所有回调状态

        Args:
            state: 回调状态字典
        """
        for callback in self.callbacks:
            state_key = getattr(callback, "state_key", callback.__class__.__name__)
            if state_key in state and hasattr(callback, "load_state_dict"):
                callback.load_state_dict(state[state_key])

    def __len__(self) -> int:
        """获取回调数量

        Returns:
            int: 回调数量
        """
        return len(self.callbacks)

    def __iter__(self):
        """迭代回调"""
        return iter(self.callbacks)

    def __getitem__(self, index: int) -> "Callback":
        """获取指定索引的回调

        Args:
            index: 回调索引

        Returns:
            Callback: 回调对象
        """
        return self.callbacks[index]

    # ============================================================================
    # 直观的专用回调方法
    # ============================================================================

    # Fit生命周期方法
    def fit_start(self, trainer: "Trainer", core_module: "CoreModel") -> None:
        """训练开始回调"""
        self.invoke_callbacks("on_fit_start", trainer, core_module)

    def fit_end(self, trainer: "Trainer", core_module: "CoreModel") -> None:
        """训练结束回调"""
        self.invoke_callbacks("on_fit_end", trainer, core_module)

    # 设置相关方法
    def setup(self, trainer: "Trainer", core_module: "CoreModel", stage: str) -> None:
        """设置回调"""
        self.invoke_callbacks("setup", trainer, core_module, stage=stage)

    def teardown(
        self, trainer: "Trainer", core_module: "CoreModel", stage: str
    ) -> None:
        """清理回调"""
        self.invoke_callbacks("teardown", trainer, core_module, stage=stage)

    # 训练生命周期方法
    def train_start(self, trainer: "Trainer", core_module: "CoreModel") -> None:
        """训练开始回调"""
        self.invoke_callbacks("on_train_start", trainer, core_module)

    def train_end(self, trainer: "Trainer", core_module: "CoreModel") -> None:
        """训练结束回调"""
        self.invoke_callbacks("on_train_end", trainer, core_module)

    # Epoch相关方法
    def epoch_start(self, trainer: "Trainer", core_module: "CoreModel") -> None:
        """Epoch开始回调"""
        self.invoke_callbacks("on_train_epoch_start", trainer, core_module)

    def epoch_end(self, trainer: "Trainer", core_module: "CoreModel") -> None:
        """Epoch结束回调"""
        self.invoke_callbacks("on_train_epoch_end", trainer, core_module)

    # 验证相关方法
    def validation_start(self, trainer: "Trainer", core_module: "CoreModel") -> None:
        """验证开始回调"""
        self.invoke_callbacks("on_validation_start", trainer, core_module)

    def validation_epoch_start(
        self, trainer: "Trainer", core_module: "CoreModel"
    ) -> None:
        """验证epoch开始回调"""
        self.invoke_callbacks("on_validation_epoch_start", trainer, core_module)

    def validation_epoch_end(
        self,
        trainer: "Trainer",
        core_module: "CoreModel",
        outputs: Optional[Any] = None,
    ) -> None:
        """验证epoch结束回调"""
        kwargs = {"outputs": outputs} if outputs is not None else {}
        self.invoke_callbacks("on_validation_epoch_end", trainer, core_module, **kwargs)

    def validation_end(
        self,
        trainer: "Trainer",
        core_module: "CoreModel",
        outputs: Optional[Any] = None,
    ) -> None:
        """验证结束回调"""
        kwargs = {"outputs": outputs} if outputs is not None else {}
        self.invoke_callbacks("on_validation_end", trainer, core_module, **kwargs)

    def train_batch_start(
        self,
        trainer: "Trainer",
        core_module: "CoreModel",
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> Any:
        """训练批次开始回调, 支持回调替换 batch

        回调的 ``on_train_batch_start`` 返回非 None 值时, 该值替换当前
        batch (契约见 ``Callback.on_train_batch_start``). 多个回调替换时
        取最后一个非 None 返回值, 返回值将传给 ``training_step``.
        """
        # Use a dedicated loop so each callback observes the latest batch.
        # ``invoke_callbacks`` cannot express this because it expands one
        # immutable kwargs mapping for all callbacks.
        for callback in self.callbacks:
            if not hasattr(callback, "on_train_batch_start"):
                continue

            callback_name = callback.__class__.__name__
            start_time = time.time()
            try:
                result = callback.on_train_batch_start(
                    trainer,
                    core_module,
                    batch=batch,
                    batch_idx=batch_idx,
                    dataloader_idx=dataloader_idx,
                )
                if result is not None:
                    batch = result
                self._record_execution_stats(
                    callback_name,
                    "on_train_batch_start",
                    time.time() - start_time,
                    success=True,
                )
            except Exception as error:
                self._record_execution_stats(
                    callback_name,
                    "on_train_batch_start",
                    time.time() - start_time,
                    success=False,
                    error=error,
                )
                self._handle_callback_error(callback, "on_train_batch_start", error)
                if self.fast_fail or bool(getattr(callback, "fast_fail", False)):
                    raise TrainingError(
                        f"Callback {callback_name}.on_train_batch_start failed in fast_fail mode: {error}"
                    ) from error
        return batch

    def train_batch_end(
        self,
        trainer: "Trainer",
        core_module: "CoreModel",
        outputs: Any,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """训练批次结束回调"""
        self.invoke_callbacks(
            "on_train_batch_end",
            trainer,
            core_module,
            outputs=outputs,
            batch=batch,
            batch_idx=batch_idx,
            dataloader_idx=dataloader_idx,
        )

    def validation_batch_start(
        self,
        trainer: "Trainer",
        core_module: "CoreModel",
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """验证批次开始回调"""
        self.invoke_callbacks(
            "on_validation_batch_start",
            trainer,
            core_module,
            batch=batch,
            batch_idx=batch_idx,
            dataloader_idx=dataloader_idx,
        )

    def validation_batch_end(
        self,
        trainer: "Trainer",
        core_module: "CoreModel",
        outputs: Any,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """验证批次结束回调"""
        self.invoke_callbacks(
            "on_validation_batch_end",
            trainer,
            core_module,
            outputs=outputs,
            batch=batch,
            batch_idx=batch_idx,
            dataloader_idx=dataloader_idx,
        )

    # 测试相关方法
    def test_start(self, trainer: "Trainer", core_module: "CoreModel") -> None:
        """测试开始回调"""
        self.invoke_callbacks("on_test_start", trainer, core_module)

    def test_epoch_start(self, trainer: "Trainer", core_module: "CoreModel") -> None:
        """测试epoch开始回调"""
        self.invoke_callbacks("on_test_epoch_start", trainer, core_module)

    def test_epoch_end(self, trainer: "Trainer", core_module: "CoreModel") -> None:
        """测试epoch结束回调"""
        self.invoke_callbacks("on_test_epoch_end", trainer, core_module)

    def test_end(self, trainer: "Trainer", core_module: "CoreModel") -> None:
        """测试结束回调"""
        self.invoke_callbacks("on_test_end", trainer, core_module)

    def test_batch_start(
        self,
        trainer: "Trainer",
        core_module: "CoreModel",
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """测试批次开始回调"""
        self.invoke_callbacks(
            "on_test_batch_start",
            trainer,
            core_module,
            batch=batch,
            batch_idx=batch_idx,
            dataloader_idx=dataloader_idx,
        )

    def test_batch_end(
        self,
        trainer: "Trainer",
        core_module: "CoreModel",
        outputs: Any,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """测试批次结束回调"""
        self.invoke_callbacks(
            "on_test_batch_end",
            trainer,
            core_module,
            outputs=outputs,
            batch=batch,
            batch_idx=batch_idx,
            dataloader_idx=dataloader_idx,
        )

    # 预测相关方法
    def predict_start(self, trainer: "Trainer", core_module: "CoreModel") -> None:
        """预测开始回调"""
        self.invoke_callbacks("on_predict_start", trainer, core_module)

    def predict_epoch_start(self, trainer: "Trainer", core_module: "CoreModel") -> None:
        """预测epoch开始回调"""
        self.invoke_callbacks("on_predict_epoch_start", trainer, core_module)

    def predict_epoch_end(self, trainer: "Trainer", core_module: "CoreModel") -> None:
        """预测epoch结束回调"""
        self.invoke_callbacks("on_predict_epoch_end", trainer, core_module)

    def predict_end(self, trainer: "Trainer", core_module: "CoreModel") -> None:
        """预测结束回调"""
        self.invoke_callbacks("on_predict_end", trainer, core_module)

    def predict_batch_start(
        self,
        trainer: "Trainer",
        core_module: "CoreModel",
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """预测批次开始回调"""
        self.invoke_callbacks(
            "on_predict_batch_start",
            trainer,
            core_module,
            batch=batch,
            batch_idx=batch_idx,
            dataloader_idx=dataloader_idx,
        )

    def predict_batch_end(
        self,
        trainer: "Trainer",
        core_module: "CoreModel",
        outputs: Any,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """预测批次结束回调"""
        self.invoke_callbacks(
            "on_predict_batch_end",
            trainer,
            core_module,
            outputs=outputs,
            batch=batch,
            batch_idx=batch_idx,
            dataloader_idx=dataloader_idx,
        )

    # 检查点相关方法
    def save_checkpoint(self, trainer: "Trainer", core_module: "CoreModel") -> None:
        """保存检查点回调"""
        self.invoke_callbacks("on_save_checkpoint", trainer, core_module)

    def load_checkpoint(
        self, trainer: "Trainer", core_module: "CoreModel", checkpoint: Any
    ) -> None:
        """加载检查点回调"""
        for callback in self.callbacks:
            if not hasattr(callback, "on_load_checkpoint"):
                continue

            callback_name = callback.__class__.__name__
            method = getattr(callback, "on_load_checkpoint")
            start_time = time.time()
            try:
                signature = inspect.signature(method)
                has_var_keyword = any(
                    parameter.kind == inspect.Parameter.VAR_KEYWORD
                    for parameter in signature.parameters.values()
                )
                if "checkpoint" in signature.parameters or has_var_keyword:
                    method(trainer, core_module, checkpoint=checkpoint)
                else:
                    method(trainer, core_module)

                execution_time = time.time() - start_time
                self._record_execution_stats(
                    callback_name,
                    "on_load_checkpoint",
                    execution_time,
                    success=True,
                )
            except Exception as e:
                execution_time = time.time() - start_time
                self._record_execution_stats(
                    callback_name,
                    "on_load_checkpoint",
                    execution_time,
                    success=False,
                    error=e,
                )
                self._handle_callback_error(callback, "on_load_checkpoint", e)
                if self.fast_fail or bool(getattr(callback, "fast_fail", False)):
                    raise TrainingError(
                        f"Callback {callback.__class__.__name__}.on_load_checkpoint "
                        f"failed in fast_fail mode: {e}"
                    ) from e

    def _new_errors(self) -> List[Dict[str, Any]]:
        """返回自上次 report/raise 以来新增的错误记录."""
        pending = self._error_count - self._reported_error_count
        if pending <= 0:
            return []
        # 错误历史超过 _max_errors 时会从队首弹出, 按数量取尾部即可.
        return self._error_history[max(0, len(self._error_history) - pending) :]

    def report_epoch_errors(self) -> None:
        """汇总并打印自上次调用以来新增的回调失败."""
        new_errors = self._new_errors()
        if not new_errors:
            return
        self._reported_error_count = self._error_count
        summary = "; ".join(
            f"{error['callback']}.{error['hook']}: {error['error']}"
            for error in new_errors
        )
        self._logger.error("本周期有 %d 个回调失败: %s", len(new_errors), summary)
        print(f"[CallbackList] 本周期有 {len(new_errors)} 个回调失败:")
        for error in new_errors:
            print(f"  - {error['callback']}.{error['hook']}: {error['error']}")

    def raise_errors(self) -> None:
        """把自上次调用以来新增的回调失败以 TrainingError 抛出."""
        new_errors = self._new_errors()
        if not new_errors:
            return
        self._reported_error_count = self._error_count
        summary = "; ".join(
            f"{error['callback']}.{error['hook']}: {error['error']}"
            for error in new_errors
        )
        raise TrainingError(f"本周期有 {len(new_errors)} 个回调失败: {summary}")

    # ========================================
    # 错误处理和性能监控辅助方法
    # ========================================

    def _record_execution_stats(
        self,
        callback_name: str,
        hook_name: str,
        execution_time: float,
        success: bool,
        error: Optional[Exception] = None,
    ):
        """记录回调执行统计信息

        Args:
            callback_name: 回调名称
            hook_name: 钩子名称
            execution_time: 执行时间
            success: 是否成功
            error: 错误对象(如果失败)
        """
        key = f"{callback_name}.{hook_name}"

        if key not in self._execution_stats:
            self._execution_stats[key] = {
                "total_calls": 0,
                "success_calls": 0,
                "failed_calls": 0,
                "total_time": 0.0,
                "avg_time": 0.0,
                "max_time": 0.0,
                "min_time": float("inf"),
                "last_error": None,
            }

        stats = self._execution_stats[key]
        stats["total_calls"] += 1
        stats["total_time"] += execution_time
        stats["avg_time"] = stats["total_time"] / stats["total_calls"]
        stats["max_time"] = max(stats["max_time"], execution_time)
        stats["min_time"] = min(stats["min_time"], execution_time)

        if success:
            stats["success_calls"] += 1
        else:
            stats["failed_calls"] += 1
            stats["last_error"] = str(error)

    def get_execution_stats(self) -> Dict[str, Any]:
        """获取执行统计信息

        Returns:
            Dict[str, Any]: 执行统计信息
        """
        return self._execution_stats.copy()

    def get_error_history(self) -> List[Dict[str, Any]]:
        """获取错误历史记录

        Returns:
            List[Dict[str, Any]]: 错误历史记录
        """
        return self._error_history.copy()

    def reset_stats(self):
        """重置统计信息"""
        self._execution_stats.clear()
        self._error_history.clear()
        self._error_count = 0
        self._reported_error_count = 0

    def print_performance_summary(self):
        """打印性能摘要"""
        if not self._execution_stats:
            print("No callback execution statistics available.")
            return

        print("\n" + "=" * 80)
        print("CALLBACK PERFORMANCE SUMMARY")
        print("=" * 80)

        for key, stats in self._execution_stats.items():
            success_rate = (
                (stats["success_calls"] / stats["total_calls"]) * 100
                if stats["total_calls"] > 0
                else 0
            )

            print(f"\n{key}:")
            print(f"  Total calls: {stats['total_calls']}")
            print(f"  Success rate: {success_rate:.1f}%")
            print(f"  Avg time: {stats['avg_time']:.4f}s")
            print(f"  Max time: {stats['max_time']:.4f}s")
            print(f"  Min time: {stats['min_time']:.4f}s")

            if stats["failed_calls"] > 0:
                print(f"  Last error: {stats['last_error']}")

        if self._error_count > 0:
            print(f"\nTotal errors: {self._error_count}")
            print("Recent errors:")
            for error in self._error_history[-5:]:  # 显示最近5个错误
                print(f"  - {error['callback']}.{error['hook']}: {error['error']}")

        print("=" * 80)

    # ========================================
    # 异常处理钩子方法
    # ========================================

    def handle_exception(
        self, trainer: "Trainer", core_module: "CoreModel", exception: Exception
    ) -> None:
        """处理训练异常

        Args:
            trainer: 训练器实例
            core_module: 核心模块
            exception: 异常对象
        """
        self.invoke_callbacks("on_exception", trainer, core_module, exception=exception)
