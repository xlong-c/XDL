"""工作流导入: JSON v1 -> v2 IR, 标准 YAML -> 图, 并给出生效值差异.

导入器只做静态转换: 不 import 用户模块, 不执行 YAML 中的对象, 不启动训练.
所有未映射字段都进入 differences/unsupported, 由调用方决定是否应用.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    Any,
    Dict,
    Iterable,
    List,
    Mapping,
    MutableMapping,
    Optional,
    Sequence,
    Tuple,
)

from omegaconf import DictConfig, ListConfig, OmegaConf

from xdl.config import load_config_with_schema
from xdl.workflow import Issue

from .workflow_catalog import load_workflow_catalog
from .workflow_validator import validate_workflow

ATOMIC_TYPE_BY_KIND: Dict[str, str] = {
    "dataset": "data.source",
    "transform": "data.transform",
    "dataset_split": "data.split",
    "collate": "data.collate",
    "dataloader": "data.batch",
    "model": "model.construct",
    "loss": "loss.construct",
    "optimizer": "optim.construct",
    "scheduler": "schedule.construct",
    "metric": "metric.construct",
    "trainer": "train.loop",
    "checkpoint": "artifact.checkpoint",
    "callback": "observe.callback",
    "sink": "graph.sink",
}

RUNTIME_KIND_BY_TYPE = {value: key for key, value in ATOMIC_TYPE_BY_KIND.items()}

DEFAULT_PATHS = {
    "scripts": "scripts",
    "models": "models",
    "components": "components",
    "configs": "configs",
    "workflows": "workflows",
    "experiments": "experiments",
}


@dataclass
class ImportResult:
    ok: bool
    source_format: str
    snapshot: Optional[Dict[str, Any]] = None
    issues: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[Dict[str, Any]] = field(default_factory=list)
    differences: List[Dict[str, Any]] = field(default_factory=list)
    unsupported: List[str] = field(default_factory=list)
    effective: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "source_format": self.source_format,
            "snapshot": self.snapshot,
            "issues": self.issues,
            "warnings": self.warnings,
            "differences": self.differences,
            "unsupported": self.unsupported,
            "effective": self.effective,
        }


def import_workflow(
    source_format: str, payload: Any, *, catalog_path: Optional[str] = None
) -> ImportResult:
    """按 source_format 导入 JSON 或 YAML."""
    if source_format == "json":
        return import_json(payload, catalog_path=catalog_path)
    if source_format == "yaml":
        return import_yaml(payload, catalog_path=catalog_path)
    return ImportResult(
        ok=False,
        source_format=str(source_format),
        issues=[
            _issue(
                "invalid_source",
                f"不支持的导入格式 {source_format!r}",
                path="source_format",
            )
        ],
    )


def import_json(payload: Any, *, catalog_path: Optional[str] = None) -> ImportResult:
    result = ImportResult(ok=False, source_format="json")
    if not isinstance(payload, Mapping):
        result.issues.append(
            _issue("invalid_snapshot", "JSON 导入需要对象", path="snapshot")
        )
        return result
    raw = dict(payload)
    version = raw.get("node_graph_version", 1)
    if version == 2 or all(
        str(node.get("type", "")).strip() for node in _mapping_nodes(raw)
    ):
        converted = _normalize_existing_v2(raw)
    else:
        try:
            converted = convert_v1_to_v2(raw)
        except ValueError as exc:
            result.issues.append(_issue("invalid_snapshot", str(exc), path="snapshot"))
            return result
    catalog = load_workflow_catalog(catalog_path)
    report = validate_workflow(converted, catalog=catalog, check_registry=False)
    result.issues.extend(issue.as_dict() for issue in report.issues)
    result.warnings.extend(issue.as_dict() for issue in report.warnings)
    if report.issues:
        return result
    result.ok = True
    result.snapshot = _canonical_import(converted)
    result.effective = _effective_from_snapshot(result.snapshot)
    return result


def convert_v1_to_v2(raw: Mapping[str, Any]) -> Dict[str, Any]:
    """把旧 runtime kind/params 节点显式转成 atomic 节点与 fields."""
    raw_nodes = raw.get("nodes")
    if not isinstance(raw_nodes, list):
        raise ValueError("nodes 必须是数组")
    nodes: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for candidate in raw_nodes:
        if not isinstance(candidate, Mapping):
            raise ValueError("每个节点必须是对象")
        node_id = str(candidate.get("id", "")).strip()
        kind = str(candidate.get("kind", "")).strip()
        target = str(candidate.get("target", "")).strip()
        if not node_id or node_id in seen:
            raise ValueError(f"节点 id 缺失或重复: {node_id!r}")
        if kind not in ATOMIC_TYPE_BY_KIND:
            raise ValueError(f"节点 {node_id} 的 kind {kind!r} 没有 v2 映射")
        if not target:
            raise ValueError(f"节点 {node_id} 缺少 target")
        seen.add(node_id)
        params = candidate.get("params") or {}
        if not isinstance(params, Mapping):
            raise ValueError(f"节点 {node_id} 的 params 必须是对象")
        node = {
            "id": node_id,
            "type": ATOMIC_TYPE_BY_KIND[kind],
            "version": 1,
            "implementation": _implementation(target),
            "fields": {
                str(name): {"source": "literal", "value": _plain(value)}
                for name, value in params.items()
            },
            "mode": "active",
        }
        if isinstance(candidate.get("position"), Mapping):
            node["position"] = {
                "x": float(candidate["position"].get("x", 40)),
                "y": float(candidate["position"].get("y", 40)),
            }
        if isinstance(candidate.get("metadata"), Mapping):
            node["metadata"] = _plain(candidate["metadata"])
        nodes.append(node)
    edges = []
    for candidate in raw.get("edges") or []:
        if not isinstance(candidate, Mapping):
            raise ValueError("每条边必须是对象")
        edge = {
            "id": str(candidate.get("id", "")),
            "from": _port_ref(candidate.get("from")),
            "to": _port_ref(candidate.get("to")),
        }
        if not edge["id"] or edge["from"] is None or edge["to"] is None:
            raise ValueError("边缺少 id 或端口")
        edges.append(edge)
    snapshot = {
        "version": int(raw.get("version", 1)),
        "node_graph_version": 2,
        "name": str(raw.get("name") or "导入的工作流"),
        "execution_profile": str(raw.get("execution_profile") or "schema-v1"),
        "nodes": nodes,
        "edges": edges,
        "settings": _settings(raw.get("settings")),
    }
    step_graph = raw.get("step_graph")
    if isinstance(step_graph, Mapping):
        snapshot["step_graph"] = _convert_step_graph(step_graph)
    return snapshot


def _convert_step_graph(raw: Mapping[str, Any]) -> Dict[str, Any]:
    if all(str(node.get("type", "")).strip() for node in _mapping_nodes(raw)):
        return _normalize_existing_v2(raw)
    nodes = []
    for candidate in raw.get("nodes") or []:
        if not isinstance(candidate, Mapping):
            continue
        node = {
            "id": str(candidate.get("id", "")),
            "type": str(candidate.get("type") or candidate.get("kind") or ""),
            "version": 1,
            "implementation": _implementation(str(candidate.get("target", ""))),
            "fields": {
                str(name): {"source": "literal", "value": _plain(value)}
                for name, value in (
                    candidate.get("fields") or candidate.get("params") or {}
                ).items()
            },
            "mode": "active",
        }
        nodes.append(node)
    return {"nodes": nodes, "edges": _plain(raw.get("edges") or [])}


def _normalize_existing_v2(raw: Mapping[str, Any]) -> Dict[str, Any]:
    snapshot = _plain(dict(raw))
    snapshot.setdefault("node_graph_version", 2)
    snapshot.setdefault("name", "导入的工作流")
    snapshot.setdefault("execution_profile", "schema-v1")
    snapshot.setdefault("settings", _settings(None))
    for node in _mapping_nodes(snapshot):
        if "implementation" not in node and node.get("target"):
            node["implementation"] = _implementation(str(node["target"]))
        node.setdefault("version", 1)
        node.setdefault("mode", "active")
        fields = node.get("fields")
        if not isinstance(fields, Mapping):
            node["fields"] = {}
    return snapshot


def import_yaml(source: Any, *, catalog_path: Optional[str] = None) -> ImportResult:
    """标准 YAML -> v2 图. 只使用 OmegaConf 与 XDL schema, 不 import 组件."""
    result = ImportResult(ok=False, source_format="yaml")
    try:
        if isinstance(source, (str, Path)) and _looks_like_path(source):
            config = OmegaConf.load(str(source))
        elif isinstance(source, str):
            config = OmegaConf.create(source)
        elif isinstance(source, Mapping):
            config = OmegaConf.create(dict(source))
        elif isinstance(source, DictConfig):
            config = source
        else:
            raise ValueError("YAML 导入需要文件路径, 文本或映射")
        resolved = load_config_with_schema(config, resolve=True)
    except Exception as exc:  # noqa: BLE001 - 统一转成可读问题
        result.issues.append(
            _issue("invalid_yaml", f"YAML 解析失败: {exc}", path="yaml")
        )
        return result

    try:
        snapshot, unsupported = _yaml_to_snapshot(resolved)
    except ValueError as exc:
        result.issues.append(_issue("unsupported_yaml", str(exc), path="yaml"))
        return result
    result.unsupported = unsupported
    catalog = load_workflow_catalog(catalog_path)
    report = validate_workflow(snapshot, catalog=catalog, check_registry=False)
    result.issues.extend(issue.as_dict() for issue in report.issues)
    result.warnings.extend(issue.as_dict() for issue in report.warnings)
    if report.issues:
        return result
    result.snapshot = _canonical_import(snapshot)
    result.effective = _effective_from_snapshot(result.snapshot)
    result.differences = _compare_yaml_with_graph(resolved, result.snapshot)
    result.ok = True
    return result


def _yaml_to_snapshot(config: DictConfig) -> Tuple[Dict[str, Any], List[str]]:
    nodes: List[Dict[str, Any]] = []
    edges: List[Dict[str, Any]] = []
    unsupported: List[str] = []
    counters: Dict[str, int] = {}
    ids: set[str] = set()

    def add_node(
        kind: str, label: str, target: str, fields: Mapping[str, Any], column: int
    ) -> str:
        base = kind
        index = counters.get(kind, 0)
        counters[kind] = index + 1
        node_id = base if index == 0 else f"{base}-{index + 1}"
        while node_id in ids:
            index += 1
            counters[kind] = index + 1
            node_id = f"{base}-{index + 1}"
        ids.add(node_id)
        nodes.append(
            {
                "id": node_id,
                "type": ATOMIC_TYPE_BY_KIND[kind],
                "version": 1,
                "implementation": _implementation(target),
                "fields": {
                    str(name): {"source": "literal", "value": _plain(value)}
                    for name, value in fields.items()
                },
                "mode": "active",
                "position": {"x": 40 + column * 230, "y": 40 + index * 140},
                "metadata": {"label": label},
            }
        )
        return node_id

    def add_edge(from_node: str, from_port: str, to_node: str, to_port: str) -> None:
        edges.append(
            {
                "id": f"e-{from_node}-{from_port}-{to_node}-{to_port}",
                "from": {"node": from_node, "port": from_port},
                "to": {"node": to_node, "port": to_port},
            }
        )

    trainer = config.get("trainer")
    if not isinstance(trainer, Mapping):
        raise ValueError("缺少 trainer 配置")
    trainer_fields = {
        name: trainer.get(name)
        for name in (
            "max_epochs",
            "batch_size",
            "gradient_accumulation_steps",
            "grad_clip_max_norm",
            "precision",
        )
        if trainer.get(name) is not None
    }
    trainer_id = add_node("trainer", "训练循环", "builtin:Trainer", trainer_fields, 4)

    model_config = config.get("model")
    if isinstance(model_config, Mapping) and model_config.get("target"):
        model_id = add_node(
            "model", "模型", str(model_config["target"]), _params(model_config), 2
        )
        add_edge(model_id, "module", trainer_id, "model")
    else:
        model_id = ""
        unsupported.append("model 不是可映射的 target/params 结构")

    optimizer_config = (
        config.get("optimization", {}).get("optimizer")
        if config.get("optimization")
        else None
    )
    optimizer_id = ""
    if isinstance(optimizer_config, Mapping) and optimizer_config.get("target"):
        optimizer_id = add_node(
            "optimizer",
            "优化器",
            str(optimizer_config["target"]),
            _params(optimizer_config),
            3,
        )
        add_edge(optimizer_id, "optimizer", trainer_id, "optimizer")
        if model_id:
            add_edge(model_id, "module", optimizer_id, "model")
    else:
        unsupported.append("optimization.optimizer 未映射")

    scheduler_config = (
        config.get("optimization", {}).get("scheduler")
        if config.get("optimization")
        else None
    )
    if isinstance(scheduler_config, Mapping) and scheduler_config.get("target"):
        scheduler_id = add_node(
            "scheduler",
            "学习率调度",
            str(scheduler_config["target"]),
            _params(scheduler_config),
            3,
        )
        add_edge(scheduler_id, "scheduler", trainer_id, "scheduler")
        if optimizer_id:
            add_edge(optimizer_id, "optimizer", scheduler_id, "optimizer")

    losses = config.get("loss")
    loss_items = _as_list(losses)
    if not loss_items:
        unsupported.append("loss 未映射")
    for index, loss_config in enumerate(loss_items):
        if not isinstance(loss_config, Mapping) or not loss_config.get("target"):
            unsupported.append(f"loss[{index}] 不是可映射的 target/params")
            continue
        weight = loss_config.get("weight")
        if weight not in (None, 1, 1.0):
            unsupported.append(
                f"loss[{index}].weight={weight}; 图节点暂不表达 loss 权重"
            )
        loss_id = add_node(
            "loss",
            f"损失 {index + 1}",
            str(loss_config["target"]),
            _params(loss_config),
            2,
        )
        add_edge(loss_id, "loss", trainer_id, "loss")

    for role in ("train", "val"):
        dataset_config = config.get(f"{role}_dataset")
        loader_config = config.get(f"{role}_dataloader")
        if not isinstance(dataset_config, Mapping) or not dataset_config.get("target"):
            if role == "train":
                raise ValueError("缺少可映射的 train_dataset")
            continue
        dataset_id = add_node(
            "dataset",
            f"{role} 数据集",
            str(dataset_config["target"]),
            _dataset_params(dataset_config),
            0,
        )
        transform_nodes = _add_transforms(config, role, add_node)
        if transform_nodes:
            for previous, current in zip(transform_nodes, transform_nodes[1:]):
                add_edge(previous, "pipeline", current, "pipeline")
            add_edge(transform_nodes[-1], "pipeline", dataset_id, "transform")
        if isinstance(loader_config, Mapping):
            loader_fields = _loader_params(config, role, loader_config)
            loader_id = add_node(
                "dataloader", f"{role} 批次", "builtin:DataLoader", loader_fields, 1
            )
            add_edge(dataset_id, "samples", loader_id, "dataset")
            add_edge(
                loader_id,
                "batches",
                trainer_id,
                "train_loader" if role == "train" else "val_loader",
            )
        else:
            unsupported.append(f"{role}_dataloader 未映射")

    metric_items = _as_list(config.get("metrics"))
    for index, metric_config in enumerate(metric_items):
        if not isinstance(metric_config, Mapping) or not metric_config.get("target"):
            unsupported.append(f"metrics[{index}] 不是可映射的 target/params")
            continue
        metric_id = add_node(
            "metric",
            f"指标 {index + 1}",
            str(metric_config["target"]),
            _params(metric_config),
            4,
        )
        add_edge(trainer_id, "run", metric_id, "run")

    checkpoint = config.get("checkpoint")
    if isinstance(checkpoint, Mapping):
        checkpoint_fields = {
            name: checkpoint.get(name)
            for name in (
                "save_last",
                "save_top_k",
                "monitor",
                "mode",
                "every_n_epochs",
            )
            if checkpoint.get(name) is not None
        }
        checkpoint_id = add_node(
            "checkpoint", "检查点", "builtin:ModelCheckpoint", checkpoint_fields, 4
        )
        add_edge(trainer_id, "run", checkpoint_id, "run")

    for index, callback_config in enumerate(_as_list(config.get("callbacks"))):
        if not isinstance(callback_config, Mapping) or not callback_config.get(
            "target"
        ):
            unsupported.append(f"callbacks[{index}] 不是可映射的 target/params")
            continue
        callback_id = add_node(
            "callback",
            f"回调 {index + 1}",
            str(callback_config["target"]),
            _params(callback_config),
            5,
        )
        add_edge(trainer_id, "run", callback_id, "run")

    runtime = config.get("runtime")
    seed = runtime.get("seed") if isinstance(runtime, Mapping) else None
    settings = {
        "launcher": "none",
        "devices": [],
        "runtime": {"seed": seed if isinstance(seed, int) else 42},
    }
    if isinstance(runtime, Mapping):
        for key in ("device", "output_dir", "data_dir", "experiment_name"):
            if runtime.get(key) is not None:
                unsupported.append(f"runtime.{key} 属于本机运行设置, 不进入可移植图")
    if isinstance(config.get("logging"), Mapping):
        unsupported.append("logging 属于运行设置, 不进入可移植图")

    snapshot = {
        "version": 1,
        "node_graph_version": 2,
        "name": str(
            (runtime or {}).get("experiment_name")
            or config.get("name")
            or "导入的工作流"
        ),
        "execution_profile": "schema-v1",
        "nodes": nodes,
        "edges": edges,
        "settings": settings,
    }
    return snapshot, unsupported


def _add_transforms(config: DictConfig, role: str, add_node) -> List[str]:
    transforms = config.get(f"{role}_transforms")
    if not isinstance(transforms, Mapping):
        return []
    target = str(transforms.get("target") or "")
    params = transforms.get("params") or {}
    items = params.get("transforms") if isinstance(params, Mapping) else None
    if not isinstance(items, (list, ListConfig)):
        return []
    if target and target != "torchvision.transforms:Compose":
        return []
    nodes = []
    for index, item in enumerate(items):
        if not isinstance(item, Mapping) or not item.get("target"):
            continue
        nodes.append(
            add_node(
                "transform", f"变换 {index + 1}", str(item["target"]), _params(item), 0
            )
        )
    return nodes


def _dataset_params(config: Mapping[str, Any]) -> Dict[str, Any]:
    params = dict(_params(config))
    params.pop("transform", None)
    return {key: value for key, value in params.items() if value is not None}


def _loader_params(
    config: DictConfig, role: str, loader: Mapping[str, Any]
) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    defaults = config.get("dataloader_defaults")
    if isinstance(defaults, Mapping):
        for key, value in defaults.items():
            if key != "batch_size":
                result[str(key)] = value
    params = loader.get("params")
    if isinstance(params, Mapping):
        for key, value in params.items():
            result[str(key)] = value
    trainer = config.get("trainer")
    batch_size = trainer.get("batch_size") if isinstance(trainer, Mapping) else None
    if batch_size is not None:
        result["batch_size"] = batch_size
    return {key: _plain(value) for key, value in result.items() if value is not None}


def _params(component: Mapping[str, Any]) -> Dict[str, Any]:
    params = component.get("params") or {}
    if not isinstance(params, Mapping):
        return {}
    return {
        str(key): _plain(value) for key, value in params.items() if value is not None
    }


def _effective_from_snapshot(snapshot: Mapping[str, Any]) -> Dict[str, Any]:
    effective: Dict[str, Any] = {}
    for node in snapshot.get("nodes") or []:
        if not isinstance(node, Mapping):
            continue
        type_name = str(node.get("type", ""))
        kind = RUNTIME_KIND_BY_TYPE.get(type_name)
        if not kind:
            continue
        fields = node.get("fields") or {}
        effective.setdefault(kind, []).append(
            {
                "id": node.get("id"),
                "target": (node.get("implementation") or {}).get("target"),
                "params": {
                    name: (value or {}).get("value") for name, value in fields.items()
                },
            }
        )
    settings = snapshot.get("settings") or {}
    runtime = settings.get("runtime") if isinstance(settings, Mapping) else None
    if isinstance(runtime, Mapping):
        effective["seed"] = runtime.get("seed")
    return effective


def _compare_yaml_with_graph(
    config: DictConfig, snapshot: Mapping[str, Any]
) -> List[Dict[str, Any]]:
    """比较 YAML 解析后的生效值与图中实际字段, 返回可读差异."""
    effective = _effective_from_snapshot(snapshot)
    differences: List[Dict[str, Any]] = []

    def compare(path: str, yaml_value: Any, graph_value: Any) -> None:
        if _plain(yaml_value) != _plain(graph_value):
            differences.append(
                {"path": path, "yaml": _plain(yaml_value), "graph": _plain(graph_value)}
            )

    trainer = config.get("trainer")
    trainer_node = (effective.get("trainer") or [{}])[0]
    if isinstance(trainer, Mapping):
        for name in (
            "max_epochs",
            "batch_size",
            "gradient_accumulation_steps",
            "grad_clip_max_norm",
            "precision",
        ):
            if trainer.get(name) is not None:
                compare(
                    f"trainer.{name}",
                    trainer.get(name),
                    (trainer_node.get("params") or {}).get(name),
                )

    model = config.get("model")
    model_node = (effective.get("model") or [{}])[0]
    if isinstance(model, Mapping):
        compare("model.target", model.get("target"), model_node.get("target"))
        for name, value in (model.get("params") or {}).items():
            compare(
                f"model.params.{name}",
                value,
                (model_node.get("params") or {}).get(name),
            )

    optimization = config.get("optimization")
    if isinstance(optimization, Mapping):
        for section in ("optimizer", "scheduler"):
            component = optimization.get(section)
            nodes = effective.get(section) or [{}]
            if isinstance(component, Mapping) and nodes:
                compare(
                    f"optimization.{section}.target",
                    component.get("target"),
                    nodes[0].get("target"),
                )
                for name, value in (component.get("params") or {}).items():
                    compare(
                        f"optimization.{section}.params.{name}",
                        value,
                        (nodes[0].get("params") or {}).get(name),
                    )

    for role in ("train", "val"):
        dataset = config.get(f"{role}_dataset")
        dataset_node = (effective.get("dataset") or [{}])[0 if role == "train" else -1]
        if isinstance(dataset, Mapping) and dataset_node:
            compare(
                f"{role}_dataset.target",
                dataset.get("target"),
                dataset_node.get("target"),
            )
            for name, value in (dataset.get("params") or {}).items():
                if name == "transform":
                    continue
                compare(
                    f"{role}_dataset.params.{name}",
                    value,
                    (dataset_node.get("params") or {}).get(name),
                )
        loader = config.get(f"{role}_dataloader")
        loader_nodes = effective.get("dataloader") or []
        loader_node = loader_nodes[0 if role == "train" else -1] if loader_nodes else {}
        if isinstance(loader, Mapping) and loader_node:
            expected = _loader_params(config, role, loader)
            for name, value in expected.items():
                compare(
                    f"{role}_dataloader.params.{name}",
                    value,
                    (loader_node.get("params") or {}).get(name),
                )

    seed = (
        config.get("runtime", {}).get("seed")
        if isinstance(config.get("runtime"), Mapping)
        else None
    )
    if seed is not None:
        compare("runtime.seed", seed, effective.get("seed"))
    return differences


def _canonical_import(snapshot: Mapping[str, Any]) -> Dict[str, Any]:
    result = _plain(dict(snapshot))
    result["nodes"] = sorted(
        result.get("nodes") or [], key=lambda node: str(node.get("id", ""))
    )
    result["edges"] = sorted(
        result.get("edges") or [], key=lambda edge: str(edge.get("id", ""))
    )
    return result


def _settings(raw: Any) -> Dict[str, Any]:
    settings = _plain(raw) if isinstance(raw, Mapping) else {}
    settings.setdefault("launcher", "none")
    settings.setdefault("devices", [])
    runtime = settings.get("runtime")
    if not isinstance(runtime, Mapping):
        runtime = {}
    if not isinstance(runtime.get("seed"), int):
        runtime["seed"] = 42
    settings["runtime"] = dict(runtime)
    return settings


def _implementation(target: str) -> Dict[str, str]:
    if target.startswith("builtin:"):
        return {"kind": "builtin", "target": target}
    if target.startswith("registry:"):
        return {"kind": "registered_component", "target": target}
    return {"kind": "module", "target": target}


def _port_ref(raw: Any) -> Optional[Dict[str, str]]:
    if not isinstance(raw, Mapping):
        return None
    node = str(raw.get("node", "")).strip()
    port = str(raw.get("port", "")).strip()
    if not node or not port:
        return None
    return {"node": node, "port": port}


def _mapping_nodes(raw: Mapping[str, Any]) -> Iterable[Mapping[str, Any]]:
    nodes = raw.get("nodes")
    if not isinstance(nodes, list):
        return []
    return [node for node in nodes if isinstance(node, Mapping)]


def _as_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, (list, ListConfig)):
        return list(value)
    return [value]


def _looks_like_path(value: Any) -> bool:
    if isinstance(value, Path):
        return True
    text = str(value)
    return "\n" not in text and len(text) < 4096 and Path(text).exists()


def _plain(value: Any) -> Any:
    if isinstance(value, DictConfig):
        return OmegaConf.to_container(value, resolve=False)
    if isinstance(value, ListConfig):
        return [_plain(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _issue(code: str, message: str, *, path: str = "") -> Dict[str, Any]:
    return {"code": code, "level": "error", "message": message, "path": path}


__all__ = [
    "ATOMIC_TYPE_BY_KIND",
    "ImportResult",
    "RUNTIME_KIND_BY_TYPE",
    "convert_v1_to_v2",
    "import_json",
    "import_workflow",
    "import_yaml",
]
