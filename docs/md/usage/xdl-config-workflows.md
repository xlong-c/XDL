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
- `sampler` / `batch_sampler` 也支持 `target + params`, 例如:

```yaml
val_dataloader:
  dataset: ${val_dataset}
  batch_sampler:
    target: my_project.samplers:LengthBucketBatchSampler
    params:
      batch_size: 16
```

- sampler/batch_sampler 的 `target` 使用 `module:Class` 导入路径. 构造参数未显式给出 `dataset` / `data_source` 时, 框架会检查构造函数签名自动注入当前 `dataset` (支持首位置参数).
- 配置 `batch_sampler` 时, 会自动忽略默认合并进来的 `batch_size`, `shuffle`, `sampler`, `drop_last` 参数, 由 `batch_sampler` 自行决定切批方式. `sampler` 与 `batch_sampler` 不能同时配置.

### 自动 set_epoch 钩子

训练每个 epoch 开始 (`0` 起始的 epoch 序号), 以及每次验证加载器迭代前, Trainer 会依次检查 `loader.sampler`, `loader.batch_sampler`, `loader.dataset`: 若存在可调用 `set_epoch` 则调用 `set_epoch(epoch)`, 同一对象按身份去重, 不会重复调用. 自定义按 epoch 重采样的 Dataset 或采样器无需业务脚本再访问私有属性手动触发.

## 纯评估与配置覆盖

离线评估已保存 checkpoint 时, 无需加载训练集清单:

```python
from xdl.config import setup_from_yaml
from xdl.trainer import Trainer

setup = setup_from_yaml(
    "configs/train.yaml",
    require_train=False,
    overrides={
        "val_dataloader": {"params": {"batch_size": 64}},
        "runtime": {"device": "auto"},
    },
)
trainer = Trainer.from_setup(setup)
result = trainer.validate(setup.model, setup.val_loader, ckpt_path="path/to/last_ckpt")
print(result["avg_metrics"])
```

- `require_train=False` 跳过 `train_dataset` 与 `train_dataloader` 实例化, 不再强制要求 `train_dataloader` 或 `optimization.optimizer` / `loss` 配置. 若 `val_dataloader.dataset` 引用了 `${train_dataset}` 的完整字典配置, 仍可按需构建验证数据集.
- `overrides` 在 OmegaConf 插值解析前合并到 schema v1, 未知字段会抛出 `ConfigValidationError`.
- `Trainer.validate` 不触发 `fit_start` / `train_start` 训练钩子, 但完整执行 `model.setup("validate")`, `callback_list.setup/teardown(stage="validate")`, `record_bus` 启停, `validation_*` 钩子, batch 设备迁移与 autocast, 并返回 `{"epoch": ..., "avg_metrics": ...}`. 若调用前模型处于 `train()` 模式, 结束后会恢复该模式.
- 验证指标清理 (`_step_metrics.clear_epoch()`) 在所有 `on_validation_epoch_end` 和 `on_validation_end` 回调之后执行. 回调中可直接读 `core_module.epoch_avg` 或钩子参数 `outputs` 获取本轮验证均值, 回调结束后的代码仍可通过 `core_module.last_epoch_avg` 读取.

## 断点续训与统一权重提取

断点续训配置字段为 `trainer.resume_from_checkpoint`:

```yaml
trainer:
  max_epochs: 100
  resume_from_checkpoint: ./others/checkpoints/exp1/last_checkpoint
```

`Trainer.from_setup(setup)` 会读取该字段. `trainer.fit(..., resume_from_checkpoint=...)` 显式传参时优先于配置值, 未传时回落到配置值. 该路径恢复模型权重, 优化器/调度器状态与回调状态, 并对齐 epoch 与 global_step. 框架不做隐式目录派生或路径重写; `runtime.output_dir`, `logging.log_dir`, `checkpoint.dirpath` 如需统一布局, 用 YAML 插值显式组织, 例如 `log_dir: ${runtime.output_dir}/${runtime.experiment_name}/logs`.

仅需提取模型权重做离线评估或热启动时, 使用公开工具函数:

```python
from xdl import load_weights

state_dict = load_weights("path/to/last_ckpt", component="model", map_location="cpu")
```

- `path` 支持 checkpoint 目录 (含 `checkpoint.pt`, 或 `model.safetensors` + `meta.pt`) 或直接的 `.pt` 文件路径.
- 若内容含 `state_dict[component]` 则返回该组件的 `state_dict`; 若内容本身已是扁平的 `param -> tensor` 字典则直接返回.
- 若 `component` 缺失且内容不是扁平张量字典, 抛出 `KeyError` 并列出可用组件名, 不会静默加载错误权重.

## 混合精度与精度敏感算子

启用 `precision: "bf16"` 或 `"fp16"` 时, Trainer 通过 Accelerate 接管精度, `training_step`, `validation_step`, `test_step` 和 `inference` 均统一包在 `accelerator.autocast()` 上下文中 (训练步同时位于 `accumulate()` 内), 业务代码不需要在 `validation_step` / `test_step` 中重复手写 `torch.amp.autocast`.

精度敏感算子使用提示:

- `F.binary_cross_entropy` / `F.binary_cross_entropy_with_logits`: 在低精度 autocast 下, 极端 logit 经 sigmoid 饱和后在 `bf16`/`fp16` 中容易损失精度, `fp16` 还可能因下溢出现 NaN. 建议对 logit 显式做 `.float()` (或在 `with torch.amp.autocast(..., enabled=False):` 块内用 fp32 计算损失), 并在 `fp16` 训练时确保通过 `accelerator.backward(loss)` 触发 GradScaler 梯度缩放.
- FFT / 复数算子 (`torch.fft.*`, 复数卷积或 `complex64` 张量运算): autocast 对复数 dtype 支持有限, 混用可能抛 dtype 错误或隐式降精度. 建议在 autocast 块外执行 FFT, 或进入 `torch.fft` 前显式将输入转为 `.float()` / `.cfloat()`, 结果按需转回模型计算精度.
- 指标归一化 (除法求均值, `var`, `std`) 对 `bf16` 较小数值敏感, 统计损失与指标时建议先 `.float()` 再聚合.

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
