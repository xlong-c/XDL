"""读取工作流目录中的组件元数据."""

from __future__ import annotations

import inspect
import math
from typing import Any

from xdl.workflow import NodeCatalog

from .workflow_catalog import is_builtin_target, resolve_target_component


def describe_components(catalog: NodeCatalog) -> list[dict[str, Any]]:
    """在语义预检所用的 Python 环境中读取目录组件信息."""
    result = []
    for kind in catalog.kinds.values():
        for spec in kind.targets:
            target = spec.target
            source = target.split(":", 1)[0]
            entry: dict[str, Any] = {
                "kind": kind.kind,
                "target": target,
                "source": source if source in {"builtin", "registry"} else "module",
                "available": True,
            }
            if not is_builtin_target(target):
                try:
                    component = resolve_target_component(kind.kind, target)
                except Exception:  # noqa: BLE001 - isolate optional component failures
                    entry["available"] = False
                else:
                    entry["available"] = callable(component)
                    if entry["available"]:
                        try:
                            entry["parameters"] = _parameters(component)
                        except Exception:  # noqa: BLE001 - 自定义签名读取失败时保留组件状态
                            pass
            result.append(entry)
    return result


def _parameters(component: Any) -> list[dict[str, Any]]:
    parameters = []
    for param in inspect.signature(component, eval_str=False).parameters.values():
        item: dict[str, Any] = {
            "name": param.name,
            "kind": param.kind.name.lower(),
            "required": param.default is inspect.Parameter.empty
            and param.kind not in {param.VAR_POSITIONAL, param.VAR_KEYWORD},
        }
        annotation = param.annotation
        if type(annotation) is str:
            item["annotation"] = annotation[:160]
        elif annotation is not inspect.Parameter.empty and type(annotation) is type:
            item["annotation"] = annotation.__name__
        default = param.default
        if default is not inspect.Parameter.empty:
            item["has_default"] = True
            if default is None or type(default) is bool:
                item["default"] = default
            elif type(default) is int and abs(default) < 2**53:
                item["default"] = default
            elif type(default) is float and math.isfinite(default):
                item["default"] = default
            elif type(default) is str and len(default) <= 160:
                item["default"] = default
        parameters.append(item)
    return parameters
