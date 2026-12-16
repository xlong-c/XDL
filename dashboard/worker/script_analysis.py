"""已有 Python 脚本的静态分析.

只调用 ``ast.parse``: 不 import 用户模块, 不执行顶层代码, 不触碰文件系统.
分析结果把已识别组件映射到源码范围, 未识别块保留为只读源码证据.
"""

from __future__ import annotations

import ast
import builtins
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from .workflow_import import import_yaml
from .workflow_catalog import load_workflow_catalog

SIDE_EFFECT_CALLS = {
    "open",
    "print",
    "input",
    "exit",
    "quit",
    "os.remove",
    "os.unlink",
    "os.rename",
    "os.replace",
    "os.makedirs",
    "os.mkdir",
    "os.system",
    "os.chdir",
    "os.environ",
    "shutil.copy",
    "shutil.copy2",
    "shutil.rmtree",
    "subprocess.run",
    "subprocess.call",
    "subprocess.Popen",
    "torch.save",
    "Path.touch",
    "Path.mkdir",
    "Path.unlink",
    "Path.write_text",
    "Path.write_bytes",
}
SAFE_CALLS = {
    "setup_from_yaml",
    "Trainer.from_setup",
    "trainer.fit",
    "Adam",
    "SGD",
    "CrossEntropyLoss",
    "DataLoader",
}


@dataclass
class ScriptComponent:
    id: str
    kind: str
    target: str
    params: Dict[str, Any]
    line_start: int
    line_end: int
    source: str
    status: str = "recognized"
    dependencies: List[str] = field(default_factory=list)
    config_source: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "target": self.target,
            "params": self.params,
            "line_start": self.line_start,
            "line_end": self.line_end,
            "source": self.source,
            "status": self.status,
            "dependencies": self.dependencies,
            "config_source": self.config_source,
        }


@dataclass
class UnresolvedBlock:
    code: str
    reason: str
    line_start: int
    line_end: int
    source: str
    blocking: bool = True
    bound_target: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "reason": self.reason,
            "line_start": self.line_start,
            "line_end": self.line_end,
            "source": self.source,
            "blocking": self.blocking,
            "bound_target": self.bound_target,
        }


@dataclass
class ScriptAnalysis:
    ok: bool
    path: str
    sha256: str = ""
    components: List[ScriptComponent] = field(default_factory=list)
    unresolved: List[UnresolvedBlock] = field(default_factory=list)
    issues: List[Dict[str, Any]] = field(default_factory=list)
    can_run: bool = False
    summary: Dict[str, Any] = field(default_factory=dict)
    config_ir: Optional[Dict[str, Any]] = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "path": self.path,
            "sha256": self.sha256,
            "components": [item.as_dict() for item in self.components],
            "unresolved": [item.as_dict() for item in self.unresolved],
            "issues": self.issues,
            "can_run": self.can_run,
            "summary": self.summary,
            "config_ir": self.config_ir,
        }


def analyze_script(
    path: str,
    *,
    source: Optional[str] = None,
    bindings: Optional[Sequence[Mapping[str, Any]]] = None,
    catalog_path: Optional[str] = None,
) -> ScriptAnalysis:
    script_path = Path(path).expanduser()
    result = ScriptAnalysis(ok=False, path=str(script_path))
    try:
        raw = source if source is not None else script_path.read_text(encoding="utf-8")
    except OSError as exc:
        result.issues.append(
            _issue("source_unreadable", f"无法读取脚本: {exc}", line=1)
        )
        return result
    result.sha256 = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    try:
        tree = ast.parse(raw, filename=str(script_path))
    except SyntaxError as exc:
        result.issues.append(
            {
                "code": "syntax_error",
                "level": "error",
                "message": f"语法错误: {exc.msg}",
                "line": int(exc.lineno or 1),
                "column": int(exc.offset or 1),
                "path": f"line {exc.lineno}",
            }
        )
        result.summary = {
            "lines": len(raw.splitlines()),
            "recognized": 0,
            "unresolved": 0,
        }
        return result

    source_lines = raw.splitlines()
    analyzer = _Analyzer(script_path, tree, source_lines)
    analyzer.run()
    analyzer.apply_bindings(bindings or [])
    result.components = analyzer.components
    result.unresolved = analyzer.unresolved
    result.issues = analyzer.issues
    result.config_ir = analyzer.config_ir
    blocking = [item for item in result.unresolved if item.blocking]
    result.can_run = (
        bool(result.components)
        and not blocking
        and not any(issue.get("level") == "error" for issue in result.issues)
    )
    result.summary = {
        "lines": len(source_lines),
        "recognized": len(result.components),
        "unresolved": len(result.unresolved),
        "side_effects": len(
            [item for item in result.unresolved if item.code == "side_effect"]
        ),
        "dynamic_branches": len(
            [item for item in result.unresolved if item.code == "dynamic_branch"]
        ),
    }
    result.ok = True
    return result


class _Analyzer:
    def __init__(self, path: Path, tree: ast.Module, lines: List[str]) -> None:
        self.path = path
        self.tree = tree
        self.lines = lines
        self.imports: Dict[str, str] = {}
        self.constants: Dict[str, Any] = {}
        self.variables: Dict[str, str] = {}
        self.components: List[ScriptComponent] = []
        self.unresolved: List[UnresolvedBlock] = []
        self.issues: List[Dict[str, Any]] = []
        self.config_ir: Optional[Dict[str, Any]] = None
        self.config_path: Optional[str] = None
        self.trainer_component: Optional[ScriptComponent] = None
        self.seen_side_effects: Set[int] = set()

    def run(self) -> None:
        self._collect_imports()
        self._collect_assignments()
        for node in self.tree.body:
            if isinstance(
                node,
                (
                    ast.Import,
                    ast.ImportFrom,
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                    ast.ClassDef,
                ),
            ):
                continue
            if isinstance(node, ast.Assign):
                self._handle_assignment(node)
            elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                self._handle_call(node.value, top_level=True)
            elif isinstance(node, ast.If):
                self._dynamic_block(
                    node, "dynamic_branch", "条件依赖运行期变量, 无法静态确定训练路径"
                )
                for statement in node.body + node.orelse:
                    if isinstance(statement, ast.Assign):
                        self._handle_assignment(statement)
            elif isinstance(node, (ast.For, ast.While, ast.With, ast.Try)):
                self._dynamic_block(
                    node, "dynamic_branch", "控制流块无法静态展开为训练图"
                )
        # setup_from_yaml + Trainer.fit 合并为一个 trainer 组件.
        setup_calls = [
            component for component in self.components if component.kind == "config"
        ]
        builders = [
            component
            for component in self.components
            if component.kind == "trainer-builder"
        ]
        fit_calls = [
            component for component in self.components if component.kind == "fit"
        ]
        if (setup_calls or builders) and fit_calls:
            starts = [component.line_start for component in setup_calls + builders]
            first_line = min(starts) if starts else fit_calls[0].line_start
            last = fit_calls[-1]
            trainer = ScriptComponent(
                id="trainer",
                kind="trainer",
                target="builtin:Trainer",
                params={},
                line_start=first_line,
                line_end=last.line_end,
                source=self._source(first_line, last.line_end),
                dependencies=[],
                config_source=self.config_path,
            )
            self.components = [
                item
                for item in self.components
                if item.kind not in {"config", "fit", "trainer-builder"}
            ]
            self.components.append(trainer)
            self.trainer_component = trainer
        elif not fit_calls:
            self.unresolved.append(
                UnresolvedBlock(
                    code="no_training_entry",
                    reason="未找到 trainer.fit 训练入口; 该脚本不能直接作为训练工作流",
                    line_start=1,
                    line_end=min(len(self.lines), 40) or 1,
                    source=self._source(1, min(len(self.lines), 40)),
                )
            )
        if not any(
            component.kind in {"trainer", "model", "optimizer"}
            for component in self.components
        ):
            self.issues.append(
                _issue(
                    "no_training_components",
                    "没有识别到训练组件; 可以保留为独立脚本, 但不能生成可运行图",
                    line=1,
                )
            )

    def _collect_imports(self) -> None:
        for node in self.tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.imports[alias.asname or alias.name.split(".")[0]] = alias.name
            elif isinstance(node, ast.ImportFrom) and node.module:
                for alias in node.names:
                    self.imports[alias.asname or alias.name] = (
                        f"{node.module}.{alias.name}"
                    )

    def _collect_assignments(self) -> None:
        for node in self.tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        if isinstance(
                            node.value,
                            (ast.Constant, ast.List, ast.Tuple, ast.Dict, ast.Set),
                        ):
                            try:
                                self.constants[target.id] = ast.literal_eval(node.value)
                            except (ValueError, TypeError):
                                pass

    def _handle_assignment(self, node: ast.Assign) -> None:
        for target in node.targets:
            if not isinstance(target, ast.Name):
                continue
            name = target.id
            value = node.value
            if isinstance(value, ast.Call):
                component = self._component_from_call(name, value, node)
                if component:
                    self.components.append(component)
                    self.variables[name] = component.id
                    if component.kind == "config":
                        self._read_config(component)
                elif self._is_dynamic(value):
                    self.unresolved.append(
                        UnresolvedBlock(
                            code="dynamic_component",
                            reason=f"赋值 {name} 使用运行期表达式, 无法静态确定组件",
                            line_start=node.lineno,
                            line_end=int(node.end_lineno or node.lineno),
                            source=self._source(
                                node.lineno, int(node.end_lineno or node.lineno)
                            ),
                        )
                    )
            elif isinstance(value, ast.IfExp):
                self.unresolved.append(
                    UnresolvedBlock(
                        code="dynamic_branch",
                        reason=f"{name} 由条件表达式选择, 依赖运行期变量",
                        line_start=node.lineno,
                        line_end=int(node.end_lineno or node.lineno),
                        source=self._source(
                            node.lineno, int(node.end_lineno or node.lineno)
                        ),
                    )
                )
            elif isinstance(value, (ast.Constant, ast.List, ast.Tuple, ast.Dict)):
                try:
                    self.constants[name] = ast.literal_eval(value)
                except (ValueError, TypeError):
                    pass

    def _handle_call(self, call: ast.Call, *, top_level: bool) -> None:
        qualified = self._qualified(call.func)
        line_end = int(call.end_lineno or call.lineno)
        if qualified in {"setup_from_yaml", "xdl.config.setup_from_yaml"}:
            args = [arg.value for arg in call.args if isinstance(arg, ast.Constant)]
            config_path = str(args[0]) if args else ""
            if config_path:
                self.config_path = (
                    str((self.path.parent / config_path).resolve())
                    if not Path(config_path).is_absolute()
                    else config_path
                )
            component = ScriptComponent(
                id="config",
                kind="config",
                target="xdl.config:setup_from_yaml",
                params={"config_path": config_path},
                line_start=call.lineno,
                line_end=line_end,
                source=self._source(call.lineno, line_end),
            )
            self.components.append(component)
            if config_path and not Path(self.config_path or config_path).exists():
                self.unresolved.append(
                    UnresolvedBlock(
                        code="config_missing",
                        reason=f"配置文件 {config_path!r} 不存在; 请选择配置入口",
                        line_start=call.lineno,
                        line_end=line_end,
                        source=self._source(call.lineno, line_end),
                    )
                )
            return
        if self._is_side_effect(call):
            if call.lineno not in self.seen_side_effects:
                self.seen_side_effects.add(call.lineno)
                self.unresolved.append(
                    UnresolvedBlock(
                        code="side_effect",
                        reason=f"顶层调用 {qualified or '未知函数'} 会产生副作用; 分析阶段不会执行",
                        line_start=call.lineno,
                        line_end=line_end,
                        source=self._source(call.lineno, line_end),
                    )
                )
            return
        if (
            qualified.endswith("trainer.fit")
            or qualified == "fit"
            or _attr_name(call.func) == "fit"
        ):
            component = ScriptComponent(
                id="fit",
                kind="fit",
                target="trainer.fit",
                params={},
                line_start=call.lineno,
                line_end=line_end,
                source=self._source(call.lineno, line_end),
            )
            self.components.append(component)
            return
        if top_level and qualified not in SAFE_CALLS:
            # 未识别顶层调用不阻断分析, 但明确要求用户确认.
            self.unresolved.append(
                UnresolvedBlock(
                    code="unknown_call",
                    reason=f"顶层调用 {qualified or '未知函数'} 未被映射",
                    line_start=call.lineno,
                    line_end=line_end,
                    source=self._source(call.lineno, line_end),
                    blocking=True,
                )
            )

    def _component_from_call(
        self, name: str, call: ast.Call, node: ast.Assign
    ) -> Optional[ScriptComponent]:
        qualified = self._qualified(call.func)
        line_start = node.lineno
        line_end = int(node.end_lineno or node.lineno)
        source = self._source(line_start, line_end)
        if qualified in {"setup_from_yaml", "xdl.config.setup_from_yaml"}:
            args = [arg.value for arg in call.args if isinstance(arg, ast.Constant)]
            config_path = str(args[0]) if args else ""
            if config_path:
                candidate = Path(config_path)
                resolved = (
                    candidate
                    if candidate.is_absolute()
                    else (self.path.parent / candidate)
                )
                self.config_path = str(resolved.resolve())
            component = ScriptComponent(
                id=name,
                kind="config",
                target="xdl.config:setup_from_yaml",
                params={"config_path": config_path},
                line_start=line_start,
                line_end=line_end,
                source=source,
            )
            if config_path and not Path(self.config_path or config_path).exists():
                self.unresolved.append(
                    UnresolvedBlock(
                        code="config_missing",
                        reason=f"配置文件 {config_path!r} 不存在; 请选择配置入口",
                        line_start=line_start,
                        line_end=line_end,
                        source=source,
                    )
                )
            else:
                self._read_config(component)
            return component
        if (
            qualified in {"Trainer.from_setup", "xdl.trainer.Trainer.from_setup"}
            or _attr_name(call.func) == "from_setup"
        ):
            return ScriptComponent(
                id=name,
                kind="trainer-builder",
                target="builtin:Trainer.from_setup",
                params={},
                line_start=line_start,
                line_end=line_end,
                source=source,
            )
        optimizer_target = self._optimizer_target(call.func)
        if optimizer_target:
            params, unresolved = self._literal_kwargs(
                call, line_start, line_end, source
            )
            return ScriptComponent(
                id=name,
                kind="optimizer",
                target=optimizer_target,
                params=params,
                line_start=line_start,
                line_end=line_end,
                source=source,
                dependencies=self._dependencies(call),
            )
        if (
            qualified.endswith("CrossEntropyLoss")
            or _attr_name(call.func) == "CrossEntropyLoss"
        ):
            return ScriptComponent(
                id=name,
                kind="loss",
                target="torch.nn:CrossEntropyLoss",
                params={},
                line_start=line_start,
                line_end=line_end,
                source=source,
            )
        if _attr_name(call.func) == "DataLoader":
            params, _ = self._literal_kwargs(call, line_start, line_end, source)
            return ScriptComponent(
                id=name,
                kind="dataloader",
                target="builtin:DataLoader",
                params=params,
                line_start=line_start,
                line_end=line_end,
                source=source,
                dependencies=self._dependencies(call),
            )
        if self._is_dynamic(call):
            self.unresolved.append(
                UnresolvedBlock(
                    code="dynamic_component",
                    reason=f"{name} 的构造包含运行期表达式或未注册函数, 无法映射为图节点",
                    line_start=line_start,
                    line_end=line_end,
                    source=source,
                )
            )
            return None
        if _attr_name(call.func) not in {"Tensor", "rand", "zeros", "ones", "range"}:
            self.unresolved.append(
                UnresolvedBlock(
                    code="unknown_component",
                    reason=f"{name} = {qualified or '调用'} 未在节点目录中注册",
                    line_start=line_start,
                    line_end=line_end,
                    source=source,
                )
            )
        return None

    def _optimizer_target(self, func: ast.expr) -> Optional[str]:
        name = _attr_name(func)
        if not name:
            return None
        qualified = self._qualified(func)
        optimizers = {"Adam", "SGD", "AdamW", "RMSprop", "Adagrad"}
        final = qualified.rsplit(".", 1)[-1]
        if final in optimizers and (
            qualified.startswith("torch.optim") or name in optimizers
        ):
            return f"torch.optim:{final}"
        return None

    def _literal_kwargs(
        self, call: ast.Call, line_start: int, line_end: int, source: str
    ) -> Tuple[Dict[str, Any], bool]:
        params: Dict[str, Any] = {}
        for keyword in call.keywords:
            if keyword.arg is None:
                continue
            if isinstance(keyword.value, ast.Constant):
                params[keyword.arg] = keyword.value.value
            elif isinstance(keyword.value, (ast.List, ast.Tuple)) and all(
                isinstance(item, ast.Constant) for item in keyword.value.elts
            ):
                params[keyword.arg] = [item.value for item in keyword.value.elts]
            else:
                self.unresolved.append(
                    UnresolvedBlock(
                        code="dynamic_parameter",
                        reason=f"参数 {keyword.arg} 由运行期表达式决定; 需要用户确认输入, 不使用默认值代替",
                        line_start=keyword.value.lineno,
                        line_end=int(keyword.value.end_lineno or keyword.value.lineno),
                        source=self._source(
                            keyword.value.lineno,
                            int(keyword.value.end_lineno or keyword.value.lineno),
                        ),
                        blocking=True,
                    )
                )
        return params, False

    def _dependencies(self, call: ast.Call) -> List[str]:
        names: List[str] = []
        for node in ast.walk(call):
            if (
                isinstance(node, ast.Name)
                and node.id in self.variables
                and node.id not in names
            ):
                names.append(node.id)
            elif (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id in self.variables
            ):
                if node.value.id not in names:
                    names.append(node.value.id)
        return names

    def _qualified(self, func: ast.expr) -> str:
        if isinstance(func, ast.Name):
            return self.imports.get(func.id, func.id)
        if isinstance(func, ast.Attribute):
            base = self._qualified(func.value)
            return f"{base}.{func.attr}" if base else func.attr
        return ""

    def _read_config(self, component: ScriptComponent) -> None:
        raw_path = str(component.params.get("config_path") or "")
        if not raw_path:
            return
        path = Path(self.config_path or (self.path.parent / raw_path))
        if not path.exists():
            return
        result = import_yaml(path)
        self.config_ir = result.as_dict()
        component.params["config_found"] = True
        component.params["config_sha256"] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

    def _is_side_effect(self, call: ast.Call) -> bool:
        qualified = self._qualified(call.func)
        if qualified in SIDE_EFFECT_CALLS:
            return True
        if any(
            qualified.endswith(f".{name}")
            for name in ("touch", "mkdir", "unlink", "write_text", "write_bytes")
        ):
            return True
        if isinstance(call.func, ast.Attribute):
            base = call.func
            while isinstance(base, ast.Attribute):
                base = base.value
            if (
                isinstance(base, ast.Call)
                and _attr_name(base.func) == "Path"
                and call.func.attr
                in {"touch", "mkdir", "unlink", "write_text", "write_bytes"}
            ):
                return True
        return qualified.split(".")[0] == "subprocess"

    def _is_dynamic(self, node: ast.AST) -> bool:
        for child in ast.walk(node):
            if (
                isinstance(child, ast.Name)
                and child.id not in self.constants
                and child.id not in self.imports
                and child.id not in dir(builtins)
                and child.id not in {"self"}
            ):
                if isinstance(child.ctx, ast.Load):
                    return True
        return False

    def _dynamic_block(self, node: ast.AST, code: str, reason: str) -> None:
        self.unresolved.append(
            UnresolvedBlock(
                code=code,
                reason=reason,
                line_start=node.lineno,
                line_end=int(node.end_lineno or node.lineno),
                source=self._source(node.lineno, int(node.end_lineno or node.lineno)),
            )
        )

    def apply_bindings(self, bindings: Sequence[Mapping[str, Any]]) -> None:
        if not bindings:
            return
        catalog = load_workflow_catalog()
        targets: Dict[str, Tuple[str, Dict[str, Any]]] = {}
        for kind_name, kind in catalog.kinds.items():
            for target in getattr(kind, "targets", ()) or ():
                targets[target.target] = (kind_name, target)
        for binding in bindings:
            try:
                start = int(binding.get("line_start", 0))
                end = int(binding.get("line_end", start))
                target_name = str(binding.get("target", "")).strip()
                kind_name = str(binding.get("kind", "")).strip()
            except (TypeError, ValueError):
                continue
            matched = [
                item
                for item in self.unresolved
                if item.line_start <= end and item.line_end >= start
            ]
            if not matched:
                continue
            if target_name not in targets:
                self.issues.append(
                    _issue(
                        "binding_unregistered",
                        f"绑定 target {target_name!r} 不在节点目录中",
                        line=start,
                    )
                )
                continue
            expected_kind, _ = targets[target_name]
            if kind_name and kind_name != expected_kind:
                self.issues.append(
                    _issue(
                        "binding_port_mismatch",
                        f"绑定 kind {kind_name!r} 与 {target_name!r} 的实际类型 {expected_kind!r} 不匹配",
                        line=start,
                    )
                )
                continue
            for item in matched:
                item.blocking = False
                item.bound_target = target_name
            self.components.append(
                ScriptComponent(
                    id=f"bound-{start}-{end}",
                    kind=expected_kind,
                    target=target_name,
                    params={},
                    line_start=start,
                    line_end=end,
                    source=self._source(start, end),
                    status="bound",
                )
            )

    def _source(self, start: int, end: int) -> str:
        start = max(1, start)
        end = min(len(self.lines), max(start, end))
        return "\n".join(self.lines[start - 1 : end])


def _attr_name(func: ast.expr) -> str:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _issue(code: str, message: str, *, line: int = 1) -> Dict[str, Any]:
    return {
        "code": code,
        "level": "error",
        "message": message,
        "line": line,
        "path": f"line {line}",
    }


__all__ = ["ScriptAnalysis", "ScriptComponent", "UnresolvedBlock", "analyze_script"]
