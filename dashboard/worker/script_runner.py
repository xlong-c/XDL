"""Run a pinned project entry inside its own Dashboard worker process."""

from __future__ import annotations

import ast
import hashlib
import inspect
import os
import sys
from contextlib import chdir
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import patch

from xdl.callbacks import DashboardCallback, PreviewCallback
from xdl.trainer import Trainer, TrainerControl
from .artifact_reporting import preview_reporter
from .event_sink import EventSink
from .project_env import apply_project_environment
from .script_inspector import inspect_source, yaml_fields


def _verified(path: Path, digest: str) -> str:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"{path.name} 快照摘要不匹配")
    return raw.decode()


def run_script(
    manifest: dict[str, Any], sink: EventSink, control: TrainerControl
) -> Trainer:
    cfg = manifest["script"]
    root = Path(manifest["project_root"])
    apply_project_environment(root)
    entry = root / cfg["script_path"]
    output = Path(manifest["config_path"]).parent
    source = _verified(output / "entry.py", cfg["script_sha256"])
    tree = ast.parse(source, filename=str(entry))
    info = inspect_source(source, cfg["overrides"], tree=tree)
    if not info["runnable"]:
        raise ValueError("需要单个 Trainer.fit 入口")
    if cfg["yaml_sha256"]:
        text = _verified(output / "input.yaml", cfg["yaml_sha256"])
        _, effective = yaml_fields(text, cfg["yaml_overrides"])
        target = output / "effective.yaml"
        target.write_text(effective, encoding="utf-8")
        config = info["configs"][0]
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = ast.unparse(node.func)
            if (
                func == "OmegaConf.load"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value == config
            ):
                node.args[0].value = str(target)
            elif func == "setup_from_yaml":
                keyword = next(
                    (
                        kw
                        for kw in node.keywords
                        if kw.arg == "config_path"
                        and isinstance(kw.value, ast.Constant)
                        and kw.value.value == config
                    ),
                    None,
                )
                if keyword is not None:
                    keyword.value.value = str(target)
                elif (
                    node.args
                    and isinstance(node.args[0], ast.Constant)
                    and node.args[0].value == config
                ):
                    node.args[0].value = str(target)
    original = Trainer.fit
    completed: list[Trainer] = []

    def monitored(trainer: Trainer, *args: Any, **kwargs: Any) -> Any:
        if completed:
            raise ValueError("一次脚本运行只支持一个 fit")
        bound = inspect.signature(original).bind(trainer, *args, **kwargs)
        if bound.arguments.get("control") is not None:
            raise ValueError("脚本已设置独立的训练控制器")
        bound.arguments["control"] = control
        trainer.callback_list.add_callback(
            DashboardCallback(
                sink.emit,
                every_n_steps=1,
                interval_s=manifest["metrics_interval_s"],
                validation_configured=bound.arguments.get("val_dataloader") is not None,
            )
        )
        for callback in trainer.callbacks:
            if isinstance(callback, PreviewCallback):
                callback.report_preview = preview_reporter(output, sink)
        result = original(*bound.args, **bound.kwargs)
        completed.append(trainer)
        return result

    module = ModuleType("__main__")
    module.__file__ = str(entry)
    env = {"XDL_RUN_DIR": str(output)}
    if not cfg["devices"]:
        env["CUDA_VISIBLE_DEVICES"] = ""
    with (
        chdir(root),
        patch.dict(os.environ, env),
        patch.object(
            sys,
            "argv",
            [str(entry), *[str(arg) for arg in cfg.get("script_args") or []]],
        ),
        patch.object(sys, "path", [str(entry.parent), str(root), *sys.path]),
        patch.object(Trainer, "fit", monitored),
    ):
        previous = sys.modules["__main__"]
        try:
            sys.modules["__main__"] = module
            exec(compile(tree, str(entry), "exec", dont_inherit=True), module.__dict__)
        finally:
            sys.modules["__main__"] = previous
    if not completed:
        raise ValueError("脚本未调用 XDL Trainer.fit")
    return completed[0]
