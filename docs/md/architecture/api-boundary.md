# XDL API 稳定边界

本文定义 `XDL` 对外承诺的 Python API 边界. 它不替代使用教程, 也不列出每个模型或损失函数的参数.

## 负责什么

- 定义 Stable / Provisional / Internal 三类 API.
- 说明兼容路径, 废弃策略和版本规则.

## 不负责什么

- 不提供完整使用教程.
- 不展开每个组件的参数细节.

## 稳定级别

`XDL` API 分为三类:

- Stable: 推荐用户和训练脚本直接依赖. 兼容性变更需要保留旧路径并给迁移说明.
- Provisional: 可以使用, 但仍可能随训练能力和配置系统演进调整.
- Internal: 内部实现细节, 不承诺兼容. 用户代码不要直接依赖.

当前项目版本仍是 `0.x`, Stable 表示"本仓库内优先保持兼容", 不是已经完成 `1.0` 级别冻结.

## Stable API

### 配置入口

```python
from xdl.config import setup_from_yaml, TrainSetup, load_structured_dataclass_config
```

承诺:

- `setup_from_yaml(config_path, device=None, *, require_train=True, overrides=None)` 是 YAML 配置主入口.
- 返回值是 `TrainSetup`. `require_train=False` 用于纯评估: 跳过 `train_dataset` / `train_dataloader` 构建与 optimizer/loss 强校验, 此时 `TrainSetup.train_loader` 可为 `None`.
- `overrides` 是扁平可选字典, 在插值解析前通过 `OmegaConf.merge` 合并进 structured schema, 未知键直接报错.
- `TrainSetup.trainer` / `runtime` / `logging` / `checkpoint` 是结构化配置, 训练参数不再以扁平字段暴露; `accelerate` / `deepspeed` 为可选结构化配置.
- `TrainSetup.create_model()` 返回可交给 `Trainer.fit()` 的 `CoreModel` 包装对象.

### 训练入口

```python
from xdl.trainer import CoreModel, Trainer, TrainSetupModel
```

承诺:

- `Trainer` 是训练主循环入口.
- `Trainer.fit(model, train_dataloader, val_dataloader=None, inference_data=None, resume_from_checkpoint=None)` 是训练主路径; `trainer.resume_from_checkpoint` (来自 `trainer.resume_from_checkpoint` 配置或构造参数) 在未显式传参时作为默认恢复目录.
- `Trainer.validate(model, val_dataloader, *, inference_data=None, ckpt_path=None)` 是公开验证入口, 返回 `{"epoch": ..., "avg_metrics": ...}`, 完整托管 `model.setup("validate")`, `record_bus` 启停, 设备迁移, 回调生命周期和可选 `ckpt_path` 恢复.
- `Trainer.test(model, test_dataloader)` 走 `test_step`, 托管 `model.setup("test")` 与 `record_bus` 生命周期.
- `training_step` / `validation_step` / `test_step` / `inference` 统一在 `accelerator.autocast()` 下执行 (启用 Accelerate 时).
- `trainer.checkpoint_callback` / `trainer.checkpoint_callbacks` 暴露 `ModelCheckpoint` 实例; `ModelCheckpoint` 默认 `priority=50`, 先于默认用户回调 (`priority=999`) 完成 `last` 保存, 并在所有 `on_train_end` 后回写最新 `callback_states`. 验证结束时 `epoch_avg` 与结束回调 `outputs` 均可读取本轮验证均值, `clear_epoch()` 在验证结束回调之后执行.
- `CoreModel` 是用户自定义任务逻辑的基类.
- `TrainSetupModel` 是配置流到 `CoreModel` 的适配层.

兼容路径:

```python
from xdl.trainer.core_model import CoreModel
from xdl.trainer.trainer import Trainer
from xdl.config.train_setup_model import TrainSetupModel
```

### 回调入口

```python
from xdl.callbacks import Callback
```

承诺:

- `Callback` 是自定义训练生命周期扩展的基类.
- 回调优先级规则保持稳定: 数值越小越先执行.

### Registry 入口

```python
from xdl.utils.registry import (
    Registry,
    register_model,
    register_dataset,
    register_optimizer,
    register_scheduler,
    register_loss,
    register_metric,
    register_transform,
    register_collate,
    register_callback,
    register_task,
)
```

承诺:

- `Registry` 提供注册, 查找, 列举能力.
- `register_*("Name")(ClassOrFunction)` 是自定义组件接入方式.
- 支持的注册类型保持为: `MODEL`, `DATASET`, `OPTIMIZER`, `SCHEDULER`, `LOSS`, `METRIC`, `TRANSFORM`, `COLLATE`, `CALLBACK`, `TASK`.

### 常用工具入口

```python
from xdl.utils import resolve_dtype, save_yaml, seed_everything
from xdl import load_weights  # 等价于 from xdl.utils.checkpoint import load_weights
```

`load_weights(path, component="model", map_location="cpu")` 统一加载 checkpoint 目录 (`checkpoint.pt` 或 `model.safetensors`+`meta.pt`),`.pt` 文件或单个 `.safetensors` 文件: 若 `state_dict` 中存在 `component` 键 (或 safetensors 一级前缀命中 `component`) 则返回该组件权重; 若本身已是扁平张量字典则直接返回.

### 安装后用法入口

```python
import xdl

text = xdl.get_usage_text()
xdl.print_usage()
```

命令行入口:

```bash
python -m xdl.usage
xdl-usage
```

## Provisional API

以下 API 当前可用, 但仍处于演进期:

- `xdl.analysis` 中的中间表征解析与可解释性工具, 包括 activation capture, linear probe, concept probe / TCAV, Grad-CAM 和 attention rollout.
- `xdl.config` 中的 schema dataclass 与 resolver 工具.
- Accelerate, DeepSpeed, FSDP 相关配置字段和行为.
- `PreviewCallback` 与 Dashboard 的可选预览报告, 由 `save_preview()` 提供完成文件及可选样本 ID. 返回 `None` 的任务继续使用目录扫描. 见 [Run 指标与预览契约](dashboard-workflow-ir.md#run-指标与预览契约).
- 具体内置模型, 数据集, loss, metric, optimizer, scheduler 的注册名称和参数细节.

使用这些 API 时, 建议通过测试固定自己的项目契约.

## Internal API

以下内容不承诺兼容:

- 以下划线开头的函数, 类, 属性和模块级变量.
- `xdl.config.builder`, `xdl.config.setup` 中的内部辅助函数.
- `Trainer`, `CoreModel`, callback 内部状态字段, 除公开 property 和文档明确说明的字段外.
- 临时研究, 实验, 工具目录中的脚本入口.

## 废弃策略

对 Stable API 做破坏性变更时, 遵守下面流程:

1. 新增推荐路径或新参数.
2. 旧路径继续保留, 并在必要时发出 `DeprecationWarning`.
3. 文档写清楚替代方式.
4. 至少保留一个后续版本窗口.
5. 删除旧 API 只能发生在明确的破坏性版本中.

## 版本规则

建议按语义化版本管理:

- Patch: bugfix, 文档, 测试, 非破坏性兼容修复.
- Minor: 新增公共能力, 扩展配置字段, 增加组件.
- Major: 删除或破坏 Stable API.

当前 `0.x` 阶段仍允许调整设计, 但应避免无提示破坏本文档列出的 Stable API.
