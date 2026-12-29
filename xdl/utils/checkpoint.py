"""
Checkpoint 工具函数模块
提供格式无关的保存、加载、路径生成等工具
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch

try:
    from safetensors.torch import load_file as safetensors_load_file
    from safetensors.torch import save_file as safetensors_save_file
except ImportError:
    safetensors_save_file = safetensors_load_file = None


def format_value_for_dirname(value: Any) -> str:
    """将数值转换为目录安全格式 (e.g., 0.123 -> 0p123)"""
    if isinstance(value, float):
        s = f"{value:.6f}".rstrip("0").rstrip(".")
        return ("n" if value < 0 else "") + s.replace("-", "").replace(".", "p")
    return str(value)


def generate_checkpoint_dirname(
    naming_keys: List[str], values_dict: Dict[str, Any]
) -> str:
    """生成语义化的目录名"""
    parts = [
        f"{k}_{format_value_for_dirname(values_dict[k])}"
        for k in naming_keys
        if k in values_dict
    ]
    return "_".join(parts) if parts else "checkpoint"


def flatten_state_dict(
    state_dict: Dict[str, Dict[str, torch.Tensor]],
) -> Dict[str, torch.Tensor]:
    """嵌套 dict -> 扁平 dict (module.param)"""
    return {
        f"{m}.{p}": v.detach().cpu()
        for m, params in state_dict.items()
        for p, v in params.items()
    }


def unflatten_state_dict(
    flat_dict: Dict[str, torch.Tensor],
) -> Dict[str, Dict[str, torch.Tensor]]:
    """扁平 dict -> 嵌套 dict"""
    res = {}
    for k, v in flat_dict.items():
        m, p = k.split(".", 1) if "." in k else (k, "")
        res.setdefault(m, {})[p] = v
    return res


def save_checkpoint(
    save_dir: Path, checkpoint: Dict[str, Any], format: str = "pt"
) -> None:
    """统一保存入口. 不修改传入的 checkpoint 字典."""
    save_dir.mkdir(parents=True, exist_ok=True)
    if format in ("st", "safetensors"):
        if not safetensors_save_file:
            raise ImportError("请安装 safetensors 以使用该格式")
        state_dict = checkpoint.get("state_dict", {})
        safetensors_save_file(
            flatten_state_dict(state_dict), str(save_dir / "model.safetensors")
        )
        meta = {key: value for key, value in checkpoint.items() if key != "state_dict"}
        torch.save(meta, save_dir / "meta.pt")
    else:
        torch.save(checkpoint, save_dir / "checkpoint.pt")


def detect_and_load_checkpoint(
    ckpt_path: Path, map_location: Union[str, torch.device] = "cpu"
) -> Dict[str, Any]:
    """自动识别格式并加载"""
    if not ckpt_path.is_dir():
        raise ValueError(f"需要目录路径: {ckpt_path}")

    if (ckpt_path / "checkpoint.pt").exists():
        return torch.load(str(ckpt_path / "checkpoint.pt"), map_location=map_location)

    if (ckpt_path / "model.safetensors").exists():
        if not safetensors_load_file:
            raise ImportError("请安装 safetensors 以加载该格式")
        flat = safetensors_load_file(
            str(ckpt_path / "model.safetensors"), device=str(map_location)
        )
        ckpt = (
            torch.load(str(ckpt_path / "meta.pt"), map_location=map_location)
            if (ckpt_path / "meta.pt").exists()
            else {}
        )
        ckpt["state_dict"] = unflatten_state_dict(flat)
        return ckpt

    raise FileNotFoundError(f"在 {ckpt_path} 中未找到有效节点文件")


def load_weights(
    path: Union[str, Path],
    component: Optional[str] = "model",
    map_location: Union[str, torch.device] = "cpu",
) -> Dict[str, Any]:
    """从 checkpoint 目录或文件提取模型权重 state_dict.

    - 目录: 读取目录下的 ``checkpoint.pt`` (或 ``model.safetensors`` + ``meta.pt``).
    - ``.safetensors`` 文件: 读取扁平权重; 若一级前缀命中 ``component`` (如 XDL
      保存的 ``model.xxx``), 提取该组件, 否则直接返回扁平 state_dict.
    - 其他文件: 直接 ``torch.load`` (``.pt`` / ``.pth`` 等).
    - 若内容含嵌套 ``state_dict`` (如 ``{"state_dict": {"model": ...}}``) 且存在
      ``component`` 对应键, 返回该组件的权重; 若本身已是扁平的 ``param -> tensor``
      字典, 则直接返回, 不强制要求存在 ``component`` 外层键.
    """

    ckpt_path = Path(path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint 路径不存在: {ckpt_path}")
    if ckpt_path.is_dir():
        checkpoint = detect_and_load_checkpoint(ckpt_path, map_location)
    elif ckpt_path.suffix == ".safetensors":
        if not safetensors_load_file:
            raise ImportError("请安装 safetensors 以加载该格式")
        flat = safetensors_load_file(str(ckpt_path), device=str(map_location))
        if component is not None:
            unflat = unflatten_state_dict(flat)
            if component in unflat:
                return dict(unflat[component])
        return flat
    else:
        checkpoint = torch.load(
            str(ckpt_path), map_location=map_location, weights_only=False
        )

    if not isinstance(checkpoint, Mapping):
        raise ValueError(
            f"Checkpoint 内容必须是 mapping, 实际为 {type(checkpoint).__name__}"
        )

    raw_state = checkpoint.get("state_dict", checkpoint)
    if not isinstance(raw_state, Mapping):
        raise ValueError("Checkpoint 中的 state_dict 不是 mapping")

    if component is not None and component in raw_state:
        selected = raw_state[component]
        if not isinstance(selected, Mapping):
            raise ValueError(f"Checkpoint 组件 {component!r} 不是 state_dict mapping")
        return dict(selected)

    if raw_state and all(torch.is_tensor(value) for value in raw_state.values()):
        return dict(raw_state)
    if not raw_state and component is None:
        return {}

    available = [str(k) for k, v in raw_state.items() if isinstance(v, Mapping)]
    raise KeyError(
        f"Checkpoint 中未找到组件 {component!r} (可用组件: {available}). "
        "若 checkpoint 为纯权重字典, 请确认键均为张量或传入 component=None."
    )
