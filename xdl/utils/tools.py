import random
from pathlib import Path
from typing import Any, Mapping, cast

import torch
import yaml
from torch import nn


def get_auto_device() -> torch.device:
    """选择默认训练设备: 优先 CUDA, 其次 XPU, 最后回退 CPU."""

    if torch.cuda.is_available():
        return torch.device("cuda")
    xpu = getattr(torch, "xpu", None)
    is_available = getattr(xpu, "is_available", None)
    if callable(is_available) and is_available():
        return torch.device("xpu")
    return torch.device("cpu")


def path_win2wsl(win_path: str) -> str:
    if not win_path:
        return win_path
    win_path = win_path.strip()
    if len(win_path) >= 2 and win_path[1] == ":":
        drive = win_path[0].lower()
        rest = win_path[2:].replace("\\", "/")
        return f"/mnt/{drive}{rest}"
    return win_path


def resolve_dtype(dtype_name: str, device_name: str) -> torch.dtype:
    """Resolve a common dtype name into a torch dtype."""

    name = dtype_name.lower()
    if name in ("auto", "default"):
        device_type = device_name.split(":", 1)[0].lower()
        return torch.bfloat16 if device_type in ("cuda", "xpu") else torch.float32
    mapping = {
        "fp32": torch.float32,
        "float32": torch.float32,
        "fp16": torch.float16,
        "float16": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
    }
    if name not in mapping:
        raise ValueError(f"不支持的 dtype: {dtype_name}")
    return mapping[name]


def seed_everything(seed: int) -> None:
    """Seed Python random and torch RNGs."""

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    xpu = getattr(torch, "xpu", None)
    is_available = getattr(xpu, "is_available", None)
    if xpu is not None and callable(is_available) and is_available():
        xpu.manual_seed_all(seed)


def get_device_rng_state(device: torch.device) -> torch.Tensor:
    """读取指定设备的 PyTorch RNG 状态."""

    if device.type == "cuda":
        return torch.cuda.get_rng_state(device)
    if device.type == "xpu":
        xpu = getattr(torch, "xpu", None)
        get_state = getattr(xpu, "get_rng_state", None)
        if not callable(get_state):
            raise RuntimeError("当前 PyTorch 不支持 XPU RNG 状态")
        return cast(torch.Tensor, get_state(device))
    if device.type == "cpu":
        return torch.get_rng_state()
    raise ValueError(f"不支持的 RNG 设备类型: {device.type}")


def set_device_rng_state(device: torch.device, rng_state: torch.Tensor) -> None:
    """恢复指定设备的 PyTorch RNG 状态."""

    if device.type == "cuda":
        torch.cuda.set_rng_state(rng_state, device)
        return
    if device.type == "xpu":
        xpu = getattr(torch, "xpu", None)
        set_state = getattr(xpu, "set_rng_state", None)
        if not callable(set_state):
            raise RuntimeError("当前 PyTorch 不支持 XPU RNG 状态")
        set_state(rng_state, device)
        return
    if device.type == "cpu":
        torch.set_rng_state(rng_state)
        return
    raise ValueError(f"不支持的 RNG 设备类型: {device.type}")


def save_yaml(payload: Mapping[str, Any], path: Path) -> None:
    """Save a nested mapping to YAML after converting Paths and tuples."""

    def to_plain(value: Any) -> Any:
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, Mapping):
            return {str(key): to_plain(item) for key, item in value.items()}
        if isinstance(value, tuple):
            return [to_plain(item) for item in value]
        if isinstance(value, list):
            return [to_plain(item) for item in value]
        return value

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(to_plain(payload), handle, sort_keys=False, allow_unicode=False)


def count_trainable_parameters(model: nn.Module) -> int:
    """
    计算模型可训练参数数量

    Args:
        model: PyTorch模型

    Returns:
        int: 参数总数
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_total_parameters(model: nn.Module) -> int:
    """
    计算模型总参数数量

    Args:
        model: PyTorch模型

    Returns:
        int: 参数总数
    """
    return sum(p.numel() for p in model.parameters())


def count_non_trainable_parameters(model: nn.Module) -> int:
    """
    计算模型非可训练参数数量

    Args:
        model: PyTorch模型

    Returns:
        int: 参数总数
    """
    return sum(p.numel() for p in model.parameters() if not p.requires_grad)


def format_number(num: int) -> str:
    """
    将数字格式化为人类可读的形式 (K, M, B)

    Args:
        num: 需要格式化的数字

    Returns:
        str: 格式化后的字符串
    """
    if num >= 1e9:
        return f"{num / 1e9:.2f}B"
    elif num >= 1e6:
        return f"{num / 1e6:.2f}M"
    elif num >= 1e3:
        return f"{num / 1e3:.2f}K"
    else:
        return str(num)


def print_model_parameters(obj: nn.Module) -> None:
    """
    打印对象(通常是CoreModel或nn.Module)中包含的所有模型组件的参数统计信息

    Args:
        obj: 包含nn.Module属性的对象
    """
    print("=" * 91)
    print("模型参数统计")
    print("=" * 91)

    total_params = 0
    trainable_params = 0
    frozen_params = 0

    # 中文表头手动对齐 (考虑到中文字符视觉宽度为2)
    # 模块名称(30宽, 4中文字=8宽, 补22空) | 总参数量(15宽, 4中文字=8宽, 补7空) | 可训练(15宽, 3中文字=6宽, 补9空) | 冻结(15宽, 2中文字=4宽, 补11空) | 比例(12宽, 5中文字=10宽, 补2空)
    header = f"{'模块名称' + ' ' * 22} {' ' * 7 + '总参数量'} {' ' * 9 + '可训练'} {' ' * 11 + '冻结'} {' ' * 2 + '可训练比例'}"
    print(header)
    print("-" * 91)

    # 收集要检查的模块
    modules_to_check = []

    # 1. 如果对象本身是 nn.Module, 尝试获取它的子模块
    if isinstance(obj, torch.nn.Module):
        # 使用 named_children 获取第一层子模块
        modules_to_check.extend(list(obj.named_children()))

    # 2. 检查对象的属性中是否还有其他 nn.Module (比如未注册为子模块的属性)
    if hasattr(obj, "__dict__"):
        for name, module in obj.__dict__.items():
            if isinstance(module, torch.nn.Module):
                # 避免重复添加已在 named_children 中的模块
                if not any(m is module for _, m in modules_to_check):
                    modules_to_check.append((name, module))
    elif isinstance(obj, dict):
        for name, module in obj.items():
            if isinstance(module, torch.nn.Module):
                modules_to_check.append((name, module))

    # 遍历并打印每个模块的参数
    for name, module in modules_to_check:
        module_params = sum(p.numel() for p in module.parameters())
        module_trainable = sum(
            p.numel() for p in module.parameters() if p.requires_grad
        )
        module_frozen = module_params - module_trainable

        if module_params > 0:
            trainable_ratio = (
                module_trainable / module_params * 100 if module_params > 0 else 0
            )
            # 每一行数据使用固定宽度对齐
            print(
                f"{name:<30} {module_params:>15,} {module_trainable:>15,} {module_frozen:>15,} {trainable_ratio:>11.2f}%"
            )

            total_params += module_params
            trainable_params += module_trainable
            frozen_params += module_frozen

    # 如果没有找到任何子模块, 但对象本身有参数
    if total_params == 0 and isinstance(obj, torch.nn.Module):
        total_params = sum(p.numel() for p in obj.parameters())
        trainable_params = sum(p.numel() for p in obj.parameters() if p.requires_grad)
        frozen_params = total_params - trainable_params

        if total_params > 0:
            total_trainable_ratio = trainable_params / total_params * 100
            print(
                f"{'self':<30} {total_params:>15,} {trainable_params:>15,} {frozen_params:>15,} {total_trainable_ratio:>11.2f}%"
            )

    # 打印总计
    print("-" * 91)
    total_trainable_ratio = (
        trainable_params / total_params * 100 if total_params > 0 else 0
    )
    # "总计" (2中文字=4宽, 补26空)
    print(
        f"{'总计' + ' ' * 26} {total_params:>15,} {trainable_params:>15,} {frozen_params:>15,} {total_trainable_ratio:>11.2f}%"
    )
    print("=" * 91)

    # 打印人类可读的参数量
    print("\n参数量概览:")
    print(f"  总参数量: {format_number(total_params)}")
    print(f"  可训练参数量: {format_number(trainable_params)}")
    print(f"  冻结参数量: {format_number(frozen_params)}")
    print(f"  可训练比例: {total_trainable_ratio:.2f}%")
    print()


def enable_tensor_debug_info() -> None:
    """
    Enable debug info for torch.Tensor.__repr__
    """
    if getattr(torch.Tensor, "_debug_repr_patched", False):
        return

    _original_repr = torch.Tensor.__repr__

    def _new_repr(self: torch.Tensor) -> str:
        return f"[Shape:{tuple(self.shape)} Device:{self.device} Grad:{self.requires_grad}]\n{_original_repr(self)}"

    setattr(torch.Tensor, "__repr__", _new_repr)
    setattr(torch.Tensor, "_debug_repr_patched", True)
