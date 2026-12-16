# XDL 配置工作流

本文承接 `XDL` 配置系统的使用层正文. 它聚焦"怎么通过配置组织训练组件", 不重复完整架构背景.

## 负责什么

- 说明 `setup_from_yaml()` 主链路.
- 说明 `target + params` 的基本写法.
- 说明 dataset / dataloader / collate 在配置中的关系.

## 不负责什么

- 不替代架构层对模块边界的定义.
- 不展开完整 dataset 模板规划.
- 不列出所有 schema dataclass 细节.

## 主入口

当前推荐入口:

```python
from xdl.config import setup_from_yaml

setup = setup_from_yaml("config/unified_logger_example.yaml", device="cpu")
```

主链路理解为:

```text
YAML
  -> schema / resolver
  -> builder
  -> TrainSetup
  -> TrainSetupModel / Trainer.from_setup()
```

## 设备配置与 Intel XPU

`runtime.device` 直接决定配置训练使用的设备:

- `"auto"`: 按 `CUDA -> XPU -> CPU` 自动选择, 项目内置训练配置默认使用 `auto`.
- `"xpu"` / `"xpu:0"`: 显式使用 Intel GPU, 设备规格交给 PyTorch 校验.
- `"cpu"` / `"cuda:0"` 等: 继续使用原有的显式设备语义.

调用 `setup_from_yaml(path, device="xpu")` 可以覆盖 YAML 中的 `runtime.device`;
不传 `device` 时使用 YAML 配置. 只要安装的是官方 XPU wheel 且
`torch.xpu.is_available()` 为 True, 配置构建, 模型迁移, batch 迁移, 优化器更新,
日志和 checkpoint 都在同一个训练循环内完成, 不需要为 XPU 另写训练入口.

```python
from xdl.config import setup_from_yaml
from xdl.trainer import Trainer

setup = setup_from_yaml("config/vgg_cifar10.yaml")
trainer = Trainer.from_setup(setup)
assert trainer.device.type == "xpu"  # 仅 Intel XPU 且无 CUDA 的主机

model = setup.create_model()
trainer.fit(model, setup.train_loader, setup.val_loader)
```

配置模型的训练语义:

- `TrainSetupModel.training_step()` 复用 `manual_optimization_step()`, 因此
  `trainer.gradient_accumulation_steps` 和 `trainer.grad_clip_max_norm` 对配置训练生效.
- 配置中的 scheduler 在每个训练 epoch 结束时步进一次. `MultiStepLR.milestones`
  使用 epoch 计数, 不是 batch 计数.
- 指标名为 `train_loss`, `train_<MetricClass>` 和 `val_loss`, `val_<MetricClass>`;
  `checkpoint.monitor` 必须与实际验证指标同名, 例如 `val_Accuracy`.
- `logging.enable_tensorboard: true` 需要安装 `tensorboard`. 未安装时项目会显式告警并跳过
  TensorBoard 写入, 不中断训练.

## CIFAR-10 XPU 验证

`config/vgg_cifar10.yaml` 是完整的 CIFAR-10 配置. 首次运行会将数据下载到
`runtime.data_dir` 下的 `data/` 目录. 在仅安装 XPU wheel 的 Intel Arc 主机上:

```python
from xdl.config import setup_from_yaml
from xdl.trainer import Trainer

setup = setup_from_yaml("config/vgg_cifar10.yaml")
trainer = Trainer.from_setup(setup)
model = setup.create_model()
trainer.fit(model, setup.train_loader, setup.val_loader)
```

仓库自动化用例 `tests/config/test_xpu_config.py` 覆盖 `auto` 与显式 `xpu` 两条配置路径,
以及 scheduler, metric 和 `val_Accuracy` checkpoint. 没有 XPU 的环境会自动跳过该用例.

## `target + params`

配置主链路遵循:

- 优先 structured config / dataclass schema
- YAML 组织方式以 `target + params` 为主
- 加载, 合并, 插值和容器转换优先交给 `OmegaConf`

不要在训练入口散落手写 `yaml.safe_load` 合并逻辑.

## dataset / dataloader / collate

配置侧要区分三件事:

- dataset: 样本如何定义
- dataloader: batch 如何产生
- collate: batch 字段如何拼接

基本规则:

- dataset 本身使用 `target + params`
- dataloader 通过 `dataset: ${train_dataset}` 复用 dataset 配置
- `collate_fn` 需要特殊处理时也使用 `target + params`

## 典型入口

如果要走 YAML 配置路径, 当前推荐直接在 Python 中调用:

```python
from xdl.config import setup_from_yaml
from xdl.trainer import Trainer

setup = setup_from_yaml("config/unified_logger_example.yaml", device="cpu")
model = setup.create_model()
trainer = Trainer.from_setup(setup)
trainer.fit(model, setup.train_loader, setup.val_loader)
```

## 相关阅读

- [../architecture/xdl.md](../architecture/xdl.md)
- [xdl-workflows.md](xdl-workflows.md)
- [../README.md#xdl-dataset-模板规划](../README.md#xdl-dataset-模板规划)
