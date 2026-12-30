"""Resolve the portable project environment for worker and compiler processes.

``xdl.project.yaml`` may declare extra ``python_paths`` (relative to the project
root) and ``bootstrap_imports`` modules that register custom XDL components.
Both are opt-in: projects without the descriptor, or older descriptors without
these fields, keep the default environment.
"""

from __future__ import annotations

import importlib
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import yaml

DESCRIPTOR_NAME = "xdl.project.yaml"
_MODULE_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$")


class ProjectEnvironmentError(ValueError):
    """项目描述中的运行环境字段无效."""


@dataclass(frozen=True)
class PostRunEvaluation:
    """项目声明的训练后评估命令."""

    command: tuple[str, ...]
    timeout_seconds: int


@dataclass(frozen=True)
class ProjectEnvironment:
    """解析后的项目运行环境."""

    python_paths: tuple[Path, ...] = ()
    bootstrap_imports: tuple[str, ...] = ()
    post_run_evaluation: Optional[PostRunEvaluation] = None


def load_project_environment(project_root: str | Path) -> ProjectEnvironment:
    """读取并校验项目根的 ``xdl.project.yaml`` 运行环境字段."""
    root = Path(project_root).expanduser().resolve()
    descriptor = root / DESCRIPTOR_NAME
    if not descriptor.exists():
        return ProjectEnvironment()
    if not descriptor.is_file():
        raise ProjectEnvironmentError(f"{DESCRIPTOR_NAME} 不是文件: {descriptor}")
    try:
        data: Any = yaml.safe_load(descriptor.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ProjectEnvironmentError(f"{DESCRIPTOR_NAME} 无法解析: {exc}") from exc
    if data is None:
        return ProjectEnvironment()
    if not isinstance(data, dict):
        raise ProjectEnvironmentError(f"{DESCRIPTOR_NAME} 必须是映射")
    raw_paths = data.get("python_paths")
    raw_imports = data.get("bootstrap_imports")
    if raw_paths is None:
        raw_paths = []
    if raw_imports is None:
        raw_imports = []
    if not isinstance(raw_paths, list) or not all(
        isinstance(item, str) for item in raw_paths
    ):
        raise ProjectEnvironmentError(
            f"{DESCRIPTOR_NAME} 的 python_paths 必须是字符串列表"
        )
    if not isinstance(raw_imports, list) or not all(
        isinstance(item, str) for item in raw_imports
    ):
        raise ProjectEnvironmentError(
            f"{DESCRIPTOR_NAME} 的 bootstrap_imports 必须是字符串列表"
        )

    python_paths: list[Path] = []
    for value in raw_paths:
        relative = value.strip()
        if not relative or relative != value:
            raise ProjectEnvironmentError(
                f"{DESCRIPTOR_NAME} 的 python_paths 含空路径或多余空白: {value!r}"
            )
        candidate = Path(relative)
        if candidate.is_absolute() or candidate.drive or ".." in candidate.parts:
            raise ProjectEnvironmentError(
                f"python_paths 必须是项目根内的相对路径: {value!r}"
            )
        resolved = (root / candidate).resolve()
        try:
            resolved.relative_to(root)
        except ValueError as exc:
            raise ProjectEnvironmentError(
                f"python_paths 必须是项目根内的相对路径: {value!r}"
            ) from exc
        python_paths.append(resolved)

    bootstrap_imports: list[str] = []
    for value in raw_imports:
        if not _MODULE_NAME.fullmatch(value):
            raise ProjectEnvironmentError(
                f"bootstrap_imports 含无效 Python 模块名: {value!r}"
            )
        bootstrap_imports.append(value)
    post_run_evaluation = _load_post_run_evaluation(data.get("post_run_evaluation"))
    return ProjectEnvironment(
        python_paths=tuple(python_paths),
        bootstrap_imports=tuple(bootstrap_imports),
        post_run_evaluation=post_run_evaluation,
    )


def _load_post_run_evaluation(value: Any) -> Optional[PostRunEvaluation]:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ProjectEnvironmentError("post_run_evaluation 必须是映射")
    enabled = value.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ProjectEnvironmentError("post_run_evaluation.enabled 必须是布尔值")
    raw_command = value.get("command", [])
    if not isinstance(raw_command, list) or not all(
        isinstance(item, str) for item in raw_command
    ):
        raise ProjectEnvironmentError("post_run_evaluation.command 必须是字符串列表")
    if any(not item or "\x00" in item for item in raw_command):
        raise ProjectEnvironmentError(
            "post_run_evaluation.command 不能包含空参数或 NUL 字符"
        )
    timeout = value.get("timeout_seconds", 1800)
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, int)
        or not 1 <= timeout <= 86400
    ):
        raise ProjectEnvironmentError(
            "post_run_evaluation.timeout_seconds 必须是 1 到 86400 的整数"
        )
    if not enabled:
        return None
    if not raw_command:
        raise ProjectEnvironmentError(
            "post_run_evaluation.enabled=true 时必须提供 command"
        )
    return PostRunEvaluation(command=tuple(raw_command), timeout_seconds=timeout)


def apply_project_environment(project_root: str | Path) -> ProjectEnvironment:
    """把项目运行环境注入当前进程: 追加 python_paths 并导入注册模块."""
    root = Path(project_root).expanduser().resolve()
    environment = load_project_environment(root)
    additions = [str(path) for path in environment.python_paths]
    if additions:
        missing = [path for path in additions if path not in sys.path]
        sys.path[:0] = missing
    for module_name in environment.bootstrap_imports:
        importlib.import_module(module_name)
    return environment
