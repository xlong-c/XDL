# XDL 安装与验证

本文汇总 `XDL` 当前真实可用的安装方式, 验证方式和运行入口.

## 负责什么

- 说明环境要求和安装方式.
- 给出安装后的验证命令.
- 指向当前可直接运行的训练入口.

## 不负责什么

- 不重复解释框架整体架构.
- 不承载完整配置系统说明.
- 不列出所有扩展工作流.

## 环境要求

- Python `>=3.12`
- PyTorch `>=2.0`
- Linux / macOS / Windows 均可, 当前仓库主要在 Linux 环境下维护
- GPU 不是必需; 如果要跑 CUDA 训练, 先按本机 CUDA 版本安装对应 PyTorch wheel
- 如果要跑 Intel GPU 训练, 安装带 XPU 支持的 PyTorch wheel, 并通过 `torch.xpu.is_available()` 确认驱动可用

## 推荐安装方式

### 基础安装

```bash
git clone https://github.com/xlong-c/XDL.git
cd xdl
pip install -e .
```

### 完整安装

```bash
pip install -e ".[all]"
```

### 开发环境安装

```bash
pip install -e ".[all,dev]"
```

### Intel XPU 安装 (Windows / Linux)

PyTorch 官方 XPU wheel 自带 Intel SYCL / oneMKL 运行时, 不需要安装 CUDA 版
PyTorch 或 Intel Extension for PyTorch. 先安装并验证本机 Intel 显卡驱动, 再创建
独立环境安装 XPU wheel:

```powershell
conda create --name xdl --override-channels -c conda-forge python=3.14 pip -y
conda activate xdl
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/xpu
python -m pip install -e ".[dev,safetensors]"
```

`[dev,safetensors]` 与项目 CI 的 CPU 验证集合一致. `optimization` 可选依赖包含
`triton`, `cuda-tile`, `nvidia-cutlass-dsl` 等 CUDA 专用包, 不要用 `.[all]`
安装 XPU 环境.

如果配置启用 `logging.enable_tensorboard: true` 并希望实际写入 TensorBoard 事件,
再安装项目 `logging` 可选组中的 TensorBoard 依赖:

```powershell
python -m pip install "tensorboard>=2.10.0"
```

本机 Windows + Python 3.14 的 Intel Arc B390 已验证组合:

- Python `3.14.11`
- `torch 2.15.0+xpu`
- `torchvision 0.29.2+xpu`
- `triton-xpu 3.9.0`

XPU 可用性验证:

```python
import torch

print(torch.__version__)
print(torch.xpu.is_available())
if torch.xpu.is_available():
    print(torch.xpu.get_device_name(0))
    x = torch.randn(64, 64, device="xpu")
    print((x @ x).device)
```

### 使用仓库脚本

```bash
bash scripts/install.sh base
bash scripts/install.sh full
bash scripts/install.sh dev
bash scripts/install.sh xpu
```

`xpu` 模式安装官方 XPU wheel 以及 `[dev,safetensors]`, 不安装 CUDA 专用优化依赖.

## 安装后怎样验证

### 验证包导入

```bash
python - <<'PY'
import importlib.metadata
import xdl

print(importlib.metadata.version("xdl"))
print("import xdl ok")
PY
```

### 查看安装包内用法说明

```bash
python -m xdl.usage
xdl-usage
```

Python 内也可以读取:

```python
import xdl

print(xdl.get_usage_text())
```

### 启动训练面板

从 XDL Linux x86_64 构建并安装包含 Dashboard 的 wheel 后, 无需 checkout XDL 源码或另装 Go/Node 工具链, 可以在任意项目目录前台启动:

```bash
python -m pip install ./xdl-0.1.0-py3-none-linux_x86_64.whl
cd /path/to/training-project
xdl-dashboard
```

项目需要按训练环境要求安装 XDL 的 PyTorch 及其余 Python 依赖. wheel 单独分发 Go 服务, 前端, 内置模板和 workflow 节点目录.

在 XDL 源码 checkout 中, `pip install -e .` 仍使用仓库内的 Go 后端和前端产物. 按 [Dashboard 构建说明](../../../dashboard/README.md#build) 构建后, 可在仓库外启动.

```bash
xdl-dashboard
xdl-dashboard --help
```

默认访问 <http://127.0.0.1:8765/>. 用 Ctrl+C 停止服务. 部署在远程 Linux 时可通过 SSH 隧道访问. 监听地址只接受本地回环地址.

源码 checkout 默认读取仓库中的 `dashboard/config.json`, 缺失时使用 `dashboard/config.example.json`. wheel 默认按当前工作目录作为项目根, 不要求配置文件. 两种安装均可用 `--config` 指定 JSON 配置, 相对路径以当前工作目录为基准. CLI 参数覆盖本次运行的配置, 原文件保持原样. `XDL_DASHBOARD_BINARY` 可指定预先构建的后端.

同一项目并行运行多个实例时, 为每个实例分配不同的端口, SQLite 文件和输出目录. 可以在另一个终端运行以下命令, 然后访问 <http://127.0.0.1:8766/>.

```bash
xdl-dashboard --port 8766 \
  --database-path others/dashboard/second/dashboard.sqlite \
  --output-root others/dashboard/second/runs
```

`--project-root` 的相对路径以当前工作目录为基准. `--database-path`, `--output-root`, `--frontend-dir`, `--template-catalog` 和 `--workflow-catalog` 的相对路径以生效的项目根为基准. 切换到外部项目时, 可以显式指定前端及工作流目录, 并选择与项目中的训练 YAML 匹配的模板目录. `--python-executable` 接受解释器绝对路径或 PATH 中的命令名.

Linux wheel 包含只读内置模板. 修改内置模板默认值需要通过 CLI 指定项目目录中的模板 catalog. 模板 source config 使用项目根相对路径, 应在源配置对应的位置提供训练文件.

### 验证配置构建主链路

```bash
python - <<'PY'
from xdl.config import setup_from_yaml

setup = setup_from_yaml("config/unified_logger_example.yaml", device="cpu")
print(type(setup.model).__name__)
print(type(setup.optimizer).__name__)
print(type(setup.loss_fn).__name__)
print(len(setup.train_loader.dataset))
PY
```

如果能正常输出模型, 优化器, loss 和数据集长度, 说明 schema, resolver, builder 和 `TrainSetup` 主链路已经打通.

### 验证训练设备

`Trainer(device=None)`, `Trainer(device="auto")` 和未显式覆盖的
`runtime.device` 都按 `CUDA -> XPU -> CPU` 选择设备. 也可以显式指定
`device="xpu"` 或 `device="xpu:0"`, 此时按给定规格交给 PyTorch 校验.

```python
from xdl.trainer import Trainer

trainer = Trainer(max_epochs=1, device="auto")
print(trainer.device)
```

### 验证配置驱动的 XPU 训练

`config/vgg_cifar10.yaml` 默认 `runtime.device: "auto"`, 在仅有 Intel XPU 的机器上
会解析为 `xpu`. 首次运行会下载 CIFAR-10 到 `data/`:

```python
from xdl.config import setup_from_yaml
from xdl.trainer import Trainer

setup = setup_from_yaml("config/vgg_cifar10.yaml")
trainer = Trainer.from_setup(setup)
print(setup.runtime.device, trainer.device)

model = setup.create_model()
trainer.fit(model, setup.train_loader, setup.val_loader)
```

配置训练会把 `TrainSetupModel.training_step()` 接到项目的手动优化模板,
梯度累积, 梯度裁剪, 按 epoch 步进的 scheduler 和最佳 checkpoint 均遵循配置.
验证指标与 checkpoint 监控命名见 [xdl-config-workflows.md](xdl-config-workflows.md#设备配置与-intel-xpu).

### 跑现有测试

```bash
pytest tests/config -q
```

### 跑开发检查

```bash
ruff check xdl tests config examples infer train
pyright
```

## 当前可直接运行的入口

仓库里当前清晰可见的训练入口主要有:

```bash
python train/core/pretrain/train_VAE.py
python train/core/pretrain/train_GAN.py
python train/core/pretrain/train_TwinFlow.py
```

如果要走 YAML 配置路径, 当前推荐直接在 Python 中调用:

```python
from xdl.config import setup_from_yaml
from xdl.trainer import Trainer

setup = setup_from_yaml("config/unified_logger_example.yaml", device="cpu")
model = setup.create_model()
trainer = Trainer.from_setup(setup)
trainer.fit(model, setup.train_loader, setup.val_loader)
```

## 继续阅读

- [../architecture/xdl.md](../architecture/xdl.md)
- [../architecture/api-boundary.md](../architecture/api-boundary.md)
- [index.md](index.md)
