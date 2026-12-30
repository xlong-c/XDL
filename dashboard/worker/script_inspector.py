"""Read training structure without importing user code. Bind edits to literal spans."""

from __future__ import annotations

import ast
import math
from typing import Any

_GROUPS = {
    "__init__": "模型结构",
    "forward": "前向传播",
    "setup": "模型准备",
    "configure_optimizers": "优化器",
    "training_step": "训练步骤",
    "validation_step": "验证步骤",
    "loss_function": "损失函数",
    "main": "训练入口",
}
_ENUMS = {
    "device": ("cpu", "cuda", "xpu", "auto"),
    "precision": ("fp32", "bf16", "fp16"),
}


def _name(node: ast.AST) -> str:
    return ast.unparse(node).split(".")[-1]


def _rows(body: list[ast.stmt], owner: str, depth: int = 0) -> list[dict[str, Any]]:
    rows = []
    for stmt in body:
        if isinstance(
            stmt, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef, ast.Pass)
        ) or (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)):
            continue
        if (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Call)
            and _name(stmt.value.func) == "print"
        ):
            continue
        code = ast.unparse(stmt).splitlines()[0]
        label = {
            ast.If: "条件判断",
            ast.Raise: "抛出异常",
            ast.For: "循环",
            ast.Return: "返回结果",
            ast.With: "上下文",
        }.get(type(stmt), type(stmt).__name__)
        value = getattr(stmt, "value", None)
        inputs = (
            sorted(
                {
                    n.id
                    for n in ast.walk(value)
                    if isinstance(n, ast.Name)
                    and isinstance(n.ctx, ast.Load)
                    and n.id != "self"
                }
            )
            if isinstance(value, ast.expr)
            else []
        )
        output = ""
        if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            output = ast.unparse(
                stmt.targets[0] if isinstance(stmt, ast.Assign) else stmt.target
            )
        if isinstance(value, ast.Call):
            label = ast.unparse(value.func)
        elif isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            label = output
        rows.append(
            dict(
                owner=owner,
                line=stmt.lineno,
                depth=depth,
                code=code[:320],
                label=label[:84],
                inputs=inputs[:12],
                output=output[:84],
            )
        )
        for attr in ("body", "orelse", "finalbody"):
            nested = getattr(stmt, attr, [])
            if isinstance(nested, list) and nested:
                if attr != "body":
                    rows.append(
                        dict(
                            owner=owner,
                            line=nested[0].lineno,
                            depth=depth,
                            code="else" if attr == "orelse" else "finally",
                            label=attr,
                        )
                    )
                rows.extend(_rows(nested, owner, depth + 1))
    return rows


def _validate(key: str, default: Any, value: Any) -> Any:
    if isinstance(default, float) and type(value) is int:
        value = float(value)
    if type(default) is not type(value) or (
        type(value) in (int, float) and (not math.isfinite(value) or abs(value) > 2**53)
    ):
        raise ValueError(f"{key} 参数类型或范围错误")
    if isinstance(value, str) and value not in _ENUMS.get(key, ()):
        raise ValueError(f"{key} 选项无效")
    if (
        key in ("batch_size", "epochs", "max_epochs", "num_prompts", "num_rollouts")
        and value <= 0
    ):
        raise ValueError(f"{key} 必须大于零")
    if key in ("lr", "learning_rate", "num_workers") and value < 0:
        raise ValueError(f"{key} 不可为负")
    return value


def inspect_source(
    source: str,
    overrides: dict[str, Any] | None = None,
    *,
    tree: ast.Module | None = None,
) -> dict[str, Any]:
    tree = tree or ast.parse(source)
    edits = dict(overrides or {})
    groups: dict[str, list[dict[str, Any]]] = {}
    models = []
    fields = []
    metrics = []
    nodes = list(ast.walk(tree))
    calls = sorted(
        (n for n in nodes if isinstance(n, ast.Call)), key=lambda n: n.lineno
    )
    scopes: list[ast.Module | ast.FunctionDef] = [tree]
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            if any(_name(b) == "CoreModel" for b in node.bases) or any(
                isinstance(m, ast.FunctionDef) and m.name == "training_step"
                for m in node.body
            ):
                models.append(node.name)
            for fn in node.body:
                if isinstance(fn, ast.FunctionDef) and fn.name in _GROUPS:
                    groups.setdefault(_GROUPS[fn.name], []).extend(
                        _rows(fn.body, node.name + "." + fn.name)
                    )
        if isinstance(node, ast.FunctionDef) and node.name == "main":
            scopes.append(node)
            groups["训练入口"] = _rows(node.body, "main")
    if "训练入口" not in groups:
        groups["训练入口"] = _rows(tree.body, "module")

    def register(name: str, lit: ast.expr, uses: list[int]) -> None:
        if not isinstance(lit, ast.Constant) or type(lit.value) not in (
            bool,
            int,
            float,
            str,
        ):
            return
        key = name.split(".")[-1].lower()
        if isinstance(lit.value, str) and lit.value not in _ENUMS.get(key, ()):
            return
        if type(lit.value) in (int, float) and not -(2**53) <= lit.value <= 2**53:
            return
        ident = f"{lit.lineno}:{lit.col_offset}"
        if uses and ident in edits:
            lit.value = _validate(key, lit.value, edits.pop(ident))
        fields.append(
            dict(
                id=ident,
                name=name,
                line=lit.lineno,
                value=lit.value,
                kind=type(lit.value).__name__,
                uses=uses[:10],
                editable=bool(uses),
                options=_ENUMS.get(key, ()),
            )
        )

    values: dict[str, Any] = {}
    ignored = {
        item
        for call in calls
        if _name(call.func) in ("print", "info", "debug")
        for item in ast.walk(call)
    }
    for scope in scopes:
        reads: dict[str, set[int]] = {}
        for item in ast.walk(scope):
            if (
                isinstance(item, ast.Name)
                and isinstance(item.ctx, ast.Load)
                and item not in ignored
            ):
                reads.setdefault(item.id, set()).add(item.lineno)
        for stmt in scope.body:
            if isinstance(stmt, (ast.AnnAssign, ast.Assign)) and isinstance(
                stmt.value, ast.Constant
            ):
                target = (
                    stmt.target if isinstance(stmt, ast.AnnAssign) else stmt.targets[0]
                )
                if isinstance(target, ast.Name):
                    register(target.id, stmt.value, sorted(reads.get(target.id, ())))
                    values[target.id] = stmt.value.value
    epochs = 0
    fits = []
    configs = []
    for call in calls:
        func = _name(call.func)
        if func == "fit":
            fits.append(call.lineno)
        if func == "log" and call.args and isinstance(call.args[0], ast.Constant):
            metrics.append(str(call.args[0].value))
        if (
            ast.unparse(call.func) == "OmegaConf.load"
            and call.args
            and isinstance(call.args[0], ast.Constant)
            and isinstance(call.args[0].value, str)
        ):
            configs.append(call.args[0].value)
        if ast.unparse(call.func) == "setup_from_yaml":
            config_arg: ast.expr | None = call.args[0] if call.args else None
            if config_arg is None:
                config_arg = next(
                    (kw.value for kw in call.keywords if kw.arg == "config_path"),
                    None,
                )
            if isinstance(config_arg, ast.Constant) and isinstance(
                config_arg.value, str
            ):
                configs.append(config_arg.value)
        for kw in call.keywords:
            if not kw.arg or (
                func not in ("Trainer", "DataLoader", "fit")
                and kw.arg
                not in (
                    "batch_size",
                    "lr",
                    "learning_rate",
                    "latent_dim",
                    "hidden_dim",
                    "input_dim",
                    "weight_decay",
                    "max_grad_norm",
                    "num_workers",
                )
            ):
                continue
            register(f"{func}.{kw.arg}", kw.value, [call.lineno])
            if kw.arg == "max_epochs":
                val = (
                    kw.value.value
                    if isinstance(kw.value, ast.Constant)
                    else values.get(ast.unparse(kw.value))
                )
                if type(val) is int and 0 < val < 2**31:
                    epochs = val
    if edits:
        raise ValueError("参数不存在或不可编辑, 请重新解析脚本")
    return dict(
        models=models,
        groups={k: v[:250] for k, v in groups.items() if v},
        fields=fields,
        metrics=list(dict.fromkeys(metrics)),
        fits=fits,
        runnable=len(fits) == 1,
        epochs=epochs,
        configs=list(dict.fromkeys(configs)),
    )


def yaml_fields(
    source: str, overrides: dict[str, Any] | None = None
) -> tuple[list[dict[str, Any]], str]:
    from omegaconf import OmegaConf
    import io

    edits = dict(overrides or {})
    data = OmegaConf.load(io.StringIO(source))
    obj = OmegaConf.to_container(data, resolve=False)
    fields = []

    def collect(value: Any, path: str) -> None:
        if isinstance(value, dict):
            for k, v in value.items():
                if isinstance(k, str) and k.isidentifier():
                    collect(v, f"{path}.{k}" if path else k)
        elif type(value) in (int, float, bool) or (
            isinstance(value, str) and value in _ENUMS.get(path.split(".")[-1], ())
        ):
            key = path.split(".")[-1]
            if path in edits:
                value = _validate(key, value, edits.pop(path))
                OmegaConf.update(data, path, value, merge=False)
            fields.append(
                dict(
                    id=path,
                    name=path,
                    kind=type(value).__name__,
                    value=value,
                    editable=True,
                    options=_ENUMS.get(key, ()),
                    uses=[],
                )
            )

    collect(obj, "")
    if edits:
        raise ValueError("YAML 字段不可编辑")
    return fields, OmegaConf.to_yaml(data, resolve=False)
