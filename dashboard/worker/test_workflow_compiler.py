"""Workflow compiler and schema-v1 lowering tests."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict

import pytest

from xdl.config import setup_from_yaml

from dashboard.worker.workflow_compiler import (
    CompileOptions,
    compile_workflow,
    validate_only,
)

from .conftest import REPO_ROOT, add_workflow_callbacks
from .event_sink import EventSink
from .train_worker import build_setup, run_worker

DEMO_CONFIG = REPO_ROOT / "config/vgg_cifar10_dashboard_demo.yaml"
SYSTEM_OVERRIDES = {
    "runtime.output_dir": "/tmp/xdl-workflow-test",
    "runtime.device": "cpu",
    "logging.log_dir": "/tmp/xdl-workflow-test/logs",
    "logging.enable_console": False,
    "logging.enable_tensorboard": False,
    "checkpoint.dirpath": "/tmp/xdl-workflow-test/checkpoints",
}


def _options(tmp_path: Path | None = None, **kwargs: Any) -> CompileOptions:
    return CompileOptions(
        data_root=str(REPO_ROOT / "data"),
        project_root=str(REPO_ROOT),
        output_path=None if tmp_path is None else str(tmp_path / "config.yaml"),
        system_overrides=dict(SYSTEM_OVERRIDES),
        **kwargs,
    )


def _node(payload: Dict[str, Any], node_id: str) -> Dict[str, Any]:
    for node in payload["nodes"]:
        if node["id"] == node_id:
            return node
    raise AssertionError(f"node {node_id} not found")


def _atomic_v2(payload: Dict[str, Any]) -> Dict[str, Any]:
    result = copy.deepcopy(payload)
    bindings = {
        "dataset": "data.source",
        "transform": "data.transform",
        "dataloader": "data.batch",
        "loss": "loss.construct",
        "model": "model.construct",
        "optimizer": "optim.construct",
        "scheduler": "schedule.construct",
        "metric": "metric.construct",
        "trainer": "train.loop",
        "checkpoint": "artifact.checkpoint",
        "callback": "observe.callback",
    }
    result["node_graph_version"] = 2
    for node in result["nodes"]:
        kind = node.pop("kind")
        target = node.pop("target")
        params = node.pop("params", {})
        node["type"] = bindings[kind]
        node["version"] = 1
        node["implementation"] = {
            "kind": "builtin"
            if target.startswith("builtin:")
            else "registered_component",
            "target": target,
        }
        node["fields"] = {
            name: {"source": "literal", "value": value}
            for name, value in params.items()
        }
        node["mode"] = "active"
    return result


def _resolved_config(path: Path) -> Dict[str, Any]:
    from xdl.config import load_config_with_schema, to_plain_dict

    return to_plain_dict(load_config_with_schema(path, resolve=True), resolve=True)


def test_cifar_graph_compiles_and_matches_demo_config(
    cifar_workflow: Dict[str, Any], tmp_path: Path
) -> None:
    result = compile_workflow(cifar_workflow, _options(tmp_path))
    assert result.ok, [issue.as_dict() for issue in result.issues]
    assert result.config_path
    generated = _resolved_config(Path(result.config_path))
    demo = _resolved_config(DEMO_CONFIG)

    for path in (
        ("model", "target"),
        ("model", "params", "num_classes"),
        ("model", "params", "dropout"),
        ("trainer", "max_epochs"),
        ("trainer", "batch_size"),
        ("trainer", "grad_clip_max_norm"),
        ("optimization", "optimizer", "target"),
        ("optimization", "optimizer", "params", "lr"),
        ("optimization", "optimizer", "params", "momentum"),
        ("optimization", "optimizer", "params", "weight_decay"),
        ("optimization", "scheduler", "target"),
        ("optimization", "scheduler", "params", "step_size"),
        ("train_dataset", "target"),
        ("train_dataset", "params", "size"),
        ("train_dataset", "params", "num_classes"),
        ("train_dataset", "params", "random_offset"),
        ("val_dataset", "params", "size"),
        ("train_dataloader", "params", "shuffle"),
        ("train_dataloader", "params", "drop_last"),
        ("checkpoint", "monitor"),
        ("checkpoint", "mode"),
    ):
        assert _dig(generated, path) == _dig(demo, path), path

    # 模板把 num_workers 放在 dataloader_defaults, 生成配置放在每个 loader 上;
    # 两者表达同一语义, 因此比较生效值而不是字段位置.
    assert _dig(generated, ("train_dataloader", "params", "num_workers")) == _dig(
        demo, ("dataloader_defaults", "num_workers")
    )
    assert _dig(generated, ("loss", 0, "target")) == "torch.nn:CrossEntropyLoss"
    assert _dig(generated, ("metrics", 0, "target")) == "registry:Accuracy"
    assert [
        item["target"]
        for item in _dig(generated, ("train_transforms", "params", "transforms"))
    ] == [
        item["target"]
        for item in _dig(demo, ("train_transforms", "params", "transforms"))
    ]
    assert _dig(generated, ("train_dataset", "params", "transform")) == _dig(
        demo, ("train_dataset", "params", "transform")
    )


def test_atomic_v2_graph_lowers_to_the_existing_trainer_config(
    cifar_workflow: Dict[str, Any], tmp_path: Path
) -> None:
    result = compile_workflow(_atomic_v2(cifar_workflow), _options(tmp_path))
    assert result.ok, [issue.as_dict() for issue in result.issues]
    generated = _resolved_config(Path(result.config_path))
    assert _dig(generated, ("model", "target")) == "registry:vgg11_bn"
    assert _dig(generated, ("model", "params", "num_classes")) == 10
    assert _dig(generated, ("trainer", "max_epochs")) == 1


def test_generated_config_builds_through_setup_from_yaml(
    cifar_workflow: Dict[str, Any], tmp_path: Path
) -> None:
    result = compile_workflow(cifar_workflow, _options(tmp_path))
    assert result.ok, [issue.as_dict() for issue in result.issues]
    setup = setup_from_yaml(result.config_path)
    assert setup.train_loader.batch_size == 64
    assert len(setup.train_loader.dataset) == 512
    assert len(setup.val_loader.dataset) == 128
    assert type(setup.optimizer).__name__ == "SGD"
    assert setup.trainer.max_epochs == 1
    assert [type(metric).__name__ for metric in setup.metrics] == ["Accuracy"]


def test_node_edits_reach_generated_config(
    cifar_workflow: Dict[str, Any], tmp_path: Path
) -> None:
    payload = copy.deepcopy(cifar_workflow)
    _node(payload, "model")["target"] = "registry:resnet18"
    _node(payload, "model")["params"] = {"num_classes": 10}
    _node(payload, "trainer")["params"]["batch_size"] = 32
    _node(payload, "trainer")["params"]["max_epochs"] = 4
    _node(payload, "opt")["params"]["lr"] = 0.05

    result = compile_workflow(payload, _options(tmp_path))
    assert result.ok, [issue.as_dict() for issue in result.issues]
    generated = _resolved_config(Path(result.config_path))
    assert _dig(generated, ("model", "target")) == "registry:resnet18"
    assert _dig(generated, ("trainer", "batch_size")) == 32
    assert _dig(generated, ("trainer", "max_epochs")) == 4
    assert _dig(generated, ("optimization", "optimizer", "params", "lr")) == 0.05


def test_unknown_target_is_rejected(cpu_workflow: Dict[str, Any]) -> None:
    payload = copy.deepcopy(cpu_workflow)
    _node(payload, "model")["target"] = "registry:not_registered"
    result = compile_workflow(payload, _options())
    assert not result.ok
    assert "unknown_target" in {issue.code for issue in result.issues}
    assert result.config is None


def test_schema_v1_profile_rejects_dag_only_nodes(
    cpu_workflow: Dict[str, Any],
) -> None:
    payload = copy.deepcopy(cpu_workflow)
    payload["nodes"].append(
        {"id": "ident", "kind": "identity", "target": "builtin:Identity", "params": {}}
    )
    payload["edges"].append(
        {
            "id": "e-ident",
            "from": {"node": "model", "port": "module"},
            "to": {"node": "ident", "port": "in"},
        }
    )
    payload["edges"].append(
        {
            "id": "e-ident-out",
            "from": {"node": "ident", "port": "out"},
            "to": {"node": "opt", "port": "model"},
        }
    )
    result = compile_workflow(payload, _options())
    assert not result.ok
    assert "unsupported_profile" in {issue.code for issue in result.issues}


def test_validate_only_does_not_write_files(
    cpu_workflow: Dict[str, Any], tmp_path: Path
) -> None:
    result = validate_only(
        cpu_workflow,
        CompileOptions(
            data_root=str(REPO_ROOT / "data"),
            project_root=str(REPO_ROOT),
            output_path=str(tmp_path / "config.yaml"),
            system_overrides=dict(SYSTEM_OVERRIDES),
        ),
    )
    assert result.ok
    assert not (tmp_path / "config.yaml").exists()


def test_oversized_params_are_rejected(cpu_workflow: Dict[str, Any]) -> None:
    payload = copy.deepcopy(cpu_workflow)
    _node(payload, "trainer")["params"]["max_epochs"] = 10**12
    result = compile_workflow(payload, _options())
    assert not result.ok
    assert "invalid_param" in {issue.code for issue in result.issues}


def test_dag_runtime_compiles_without_yaml(dag_workflow: Dict[str, Any]) -> None:
    result = compile_workflow(dag_workflow, _options())
    assert result.ok, [issue.as_dict() for issue in result.issues]
    assert result.execution_profile == "dag-runtime"
    assert result.config is None
    assert result.config_path == ""
    assert result.runtime_manifest["profile"] == "dag-runtime"
    assert result.runtime_manifest["topological_order"][-1] == "trainer"


@pytest.mark.parametrize("invalid", [None, "checksum", "missing test split"])
def test_data_path_param_is_resolved_under_data_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, invalid: str | None
) -> None:
    payload = {
        "version": 1,
        "name": "cifar-path",
        "execution_profile": "schema-v1",
        "nodes": [
            {
                "id": "ds",
                "kind": "dataset",
                "target": "torchvision.datasets:CIFAR10",
                "params": {"root": "cifar10", "download": False},
            },
            {
                "id": "dl",
                "kind": "dataloader",
                "target": "builtin:DataLoader",
                "params": {"shuffle": True},
            },
            {
                "id": "model",
                "kind": "model",
                "target": "registry:simple_mlp",
                "params": {"input_size": 3072},
            },
            {
                "id": "loss",
                "kind": "loss",
                "target": "torch.nn:CrossEntropyLoss",
                "params": {},
            },
            {
                "id": "opt",
                "kind": "optimizer",
                "target": "torch.optim:Adam",
                "params": {},
            },
            {
                "id": "trainer",
                "kind": "trainer",
                "target": "builtin:Trainer",
                "params": {"batch_size": 8},
            },
        ],
        "edges": [
            {
                "id": "e1",
                "from": {"node": "ds", "port": "samples"},
                "to": {"node": "dl", "port": "dataset"},
            },
            {
                "id": "e2",
                "from": {"node": "dl", "port": "batches"},
                "to": {"node": "trainer", "port": "train_loader"},
            },
            {
                "id": "e3",
                "from": {"node": "model", "port": "module"},
                "to": {"node": "trainer", "port": "model"},
            },
            {
                "id": "e4",
                "from": {"node": "loss", "port": "loss"},
                "to": {"node": "trainer", "port": "loss"},
            },
            {
                "id": "e5",
                "from": {"node": "opt", "port": "optimizer"},
                "to": {"node": "trainer", "port": "optimizer"},
            },
            {
                "id": "e6",
                "from": {"node": "model", "port": "module"},
                "to": {"node": "opt", "port": "model"},
            },
        ],
    }
    from torchvision.datasets import CIFAR10

    data_root = tmp_path / "data"
    cifar_dir = data_root / "cifar10" / CIFAR10.base_folder
    cifar_dir.mkdir(parents=True)
    (cifar_dir / "train").write_bytes(b"train fixture")
    (cifar_dir / "test").write_bytes(b"test fixture")
    (cifar_dir / "meta").write_bytes(b"metadata fixture")
    monkeypatch.setattr(
        CIFAR10, "train_list", [("train", hashlib.md5(b"train fixture").hexdigest())]
    )
    monkeypatch.setattr(
        CIFAR10, "test_list", [("test", hashlib.md5(b"test fixture").hexdigest())]
    )
    monkeypatch.setattr(
        CIFAR10,
        "meta",
        {"filename": "meta", "md5": hashlib.md5(b"metadata fixture").hexdigest()},
    )
    if invalid == "checksum":
        (cifar_dir / "train").write_bytes(b"corrupt")
    elif invalid == "missing test split":
        (cifar_dir / "test").unlink()
    result = compile_workflow(
        payload,
        CompileOptions(
            data_root=str(data_root),
            project_root=str(REPO_ROOT),
            system_overrides=dict(SYSTEM_OVERRIDES),
            check_registry=False,
        ),
    )
    if invalid:
        expected_file = "train" if invalid == "checksum" else "test"
        assert not result.ok
        assert any(
            issue.path == "nodes/ds/params/root"
            and "校验和不匹配" in issue.message
            and issue.message.endswith(expected_file)
            for issue in result.issues
        )
        assert not any("数据预览" in issue.message for issue in result.issues)
        return
    assert result.ok, [issue.as_dict() for issue in result.issues]
    assert _dig(result.config, ("train_dataset", "params", "root")) == str(
        data_root / "cifar10"
    )


def test_multiple_loss_nodes_lower_to_weighted_list(
    cpu_workflow: Dict[str, Any], tmp_path: Path
) -> None:
    payload = copy.deepcopy(cpu_workflow)
    payload["nodes"].append(
        {
            "id": "loss-2",
            "kind": "loss",
            "target": "torch.nn:MSELoss",
            "params": {},
        }
    )
    payload["edges"].append(
        {
            "id": "e-loss-2",
            "from": {"node": "loss-2", "port": "loss"},
            "to": {"node": "trainer", "port": "loss"},
        }
    )
    result = compile_workflow(payload, _options(tmp_path))
    assert result.ok, [issue.as_dict() for issue in result.issues]
    assert [item["target"] for item in result.config["loss"]] == [
        "torch.nn:CrossEntropyLoss",
        "torch.nn:MSELoss",
    ]


def _dig(payload: Any, path: tuple) -> Any:
    current = payload
    for key in path:
        current = current[key]
    return current


def _worker_manifest(payload: Dict[str, Any], tmp_path: Path) -> Dict[str, Any]:
    snapshot_path = tmp_path / "workflow.json"
    snapshot_bytes = json.dumps(payload).encode("utf-8")
    snapshot_path.write_bytes(snapshot_bytes)
    return {
        "kind": "workflow",
        "workflow_path": str(snapshot_path),
        "workflow_snapshot_hash": hashlib.sha256(snapshot_bytes).hexdigest(),
        "config_path": str(tmp_path / "config.yaml"),
        "control_path": str(tmp_path / "control.json"),
        "system_overrides": {
            **SYSTEM_OVERRIDES,
            "runtime.output_dir": str(tmp_path),
            "logging.log_dir": str(tmp_path / "logs"),
            "checkpoint.dirpath": str(tmp_path / "checkpoints"),
        },
    }


@pytest.mark.parametrize("profile", ["schema-v1", "dag-runtime"])
def test_workflow_without_callbacks_keeps_empty_user_callbacks(
    cpu_workflow: Dict[str, Any], tmp_path: Path, profile: str
) -> None:
    cpu_workflow["execution_profile"] = profile
    manifest = _worker_manifest(cpu_workflow, tmp_path)
    assert build_setup(manifest, tmp_path / "config.yaml", EventSink()).callbacks == []


def test_worker_runs_configured_post_run_evaluation_after_training(
    cpu_workflow: Dict[str, Any], tmp_path: Path
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    command = [
        sys.executable,
        "-c",
        "import os; from pathlib import Path; "
        "Path(os.environ['XDL_REPORT_DIR'], 'metrics.json').write_text('{\\\"accuracy\\\": 0.9}')",
    ]
    descriptor = {
        "enabled": True,
        "command": command,
        "timeout_seconds": 30,
    }
    (project / "xdl.project.yaml").write_text(
        "post_run_evaluation: " + json.dumps(descriptor), encoding="utf-8"
    )
    manifest = _worker_manifest(cpu_workflow, tmp_path)
    manifest["project_root"] = str(project)

    assert run_worker(manifest, EventSink()) == 0

    report = tmp_path / "reports" / "metrics.json"
    assert json.loads(report.read_text(encoding="utf-8")) == {"accuracy": 0.9}
    assert (
        json.loads((tmp_path / "xdl_summary.json").read_text(encoding="utf-8"))[
            "status"
        ]
        == "succeeded"
    )


@pytest.mark.parametrize("profile", ["schema-v1", "dag-runtime"])
@pytest.mark.parametrize(
    ("reorder_nodes", "timer_first"),
    [(False, False), (True, False), (True, True)],
    ids=["original_graph", "reordered_graph", "timer_priority"],
)
def test_workflow_callbacks_build_and_run(
    cpu_workflow: Dict[str, Any],
    tmp_path: Path,
    profile: str,
    monkeypatch: pytest.MonkeyPatch,
    reorder_nodes: bool,
    timer_first: bool,
) -> None:
    from xdl.callbacks import (
        Callback,
        DashboardCallback,
        LearningRateMonitor,
        ModelCheckpoint,
        Timer,
    )
    from xdl.trainer import CoreModel, Trainer

    cpu_workflow["execution_profile"] = profile
    add_workflow_callbacks(cpu_workflow)
    cpu_workflow["nodes"].append(
        {"id": "ckpt", "kind": "checkpoint", "target": "builtin:ModelCheckpoint"}
    )
    cpu_workflow["edges"].append(
        {
            "id": "e-ckpt",
            "from": {"node": "trainer", "port": "run"},
            "to": {"node": "ckpt", "port": "run"},
        }
    )
    if reorder_nodes:
        cpu_workflow["nodes"].reverse()
        cpu_workflow["edges"].reverse()
        for index, node in enumerate(cpu_workflow["nodes"]):
            node["position"] = {"x": 120 * index, "y": 80}

    constructed: list[Callback] = []
    epoch_hooks: list[tuple[type[Callback], Trainer]] = []

    def track_init(cls: type[Callback]) -> Callable[..., None]:
        original = cls.__init__

        def init(callback: Callback, **kwargs: Any) -> None:
            original(callback, **kwargs)
            if cls is Timer and timer_first:
                callback.priority = 10
            constructed.append(callback)

        return init

    def track_epoch_start(
        cls: type[Callback],
    ) -> Callable[[Callback, Trainer, CoreModel], None]:
        original = cls.on_train_epoch_start

        def hook(callback: Callback, trainer: Trainer, model: CoreModel) -> None:
            epoch_hooks.append((cls, trainer))
            original(callback, trainer, model)

        return hook

    for cls in (LearningRateMonitor, Timer):
        monkeypatch.setattr(cls, "__init__", track_init(cls))
        monkeypatch.setattr(cls, "on_train_epoch_start", track_epoch_start(cls))
    compiled = compile_workflow(cpu_workflow, _options())
    assert compiled.ok, compiled.issues
    assert not constructed
    if profile == "schema-v1":
        assert compiled.config is not None
        assert compiled.config["callbacks"] == [
            {
                "target": "registry:LearningRateMonitor",
                "params": {"logging_interval": "step", "verbose": False},
            },
            {"target": "registry:Timer", "params": {"verbose": False}},
        ]

    assert run_worker(_worker_manifest(cpu_workflow, tmp_path), EventSink()) == 0
    lr, timer = constructed
    assert type(lr) is LearningRateMonitor and type(timer) is Timer
    assert (lr.logging_interval, lr.verbose, timer.verbose) == ("step", False, False)
    expected_order = (
        [Timer, LearningRateMonitor] if timer_first else [LearningRateMonitor, Timer]
    )
    assert [cls for cls, _ in epoch_hooks] == expected_order
    trainer = epoch_hooks[0][1]
    assert sum(isinstance(cb, DashboardCallback) for cb in trainer.callbacks) == 1
    assert sum(isinstance(cb, ModelCheckpoint) for cb in trainer.callbacks) == 1
    assert len(timer.state_dict()["epoch_times"]) == 1
    assert timer.state_dict()["total_training_time"] > 0
    history = lr.get_lr_history()
    assert len(history) == 1
    assert history[0]["step_type"] == "step"
    assert 0.01 in history[0]["lr_info"].values()


@pytest.mark.parametrize("profile", ["schema-v1", "dag-runtime"])
def test_worker_reports_callback_constructor_failure_before_training(
    cpu_workflow: Dict[str, Any],
    tmp_path: Path,
    profile: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from xdl.callbacks import Timer
    from xdl.config import TrainSetup
    from xdl.trainer import Trainer
    from xdl.workflow import WorkflowError

    cpu_workflow["execution_profile"] = profile
    add_workflow_callbacks(cpu_workflow)

    def fail_timer(self: Timer, **kwargs: Any) -> None:
        raise RuntimeError("test Timer construction failure")

    def unexpected_trainer(cls: type[Trainer], setup: TrainSetup) -> Trainer:
        pytest.fail("Trainer must not start after a callback construction failure")

    monkeypatch.setattr(Timer, "__init__", fail_timer)
    monkeypatch.setattr(Trainer, "from_setup", classmethod(unexpected_trainer))
    sink = EventSink()
    with pytest.raises(
        WorkflowError, match=r"z-timer .*registry:Timer.*construction failure"
    ) as exc:
        run_worker(_worker_manifest(cpu_workflow, tmp_path), sink)

    stream = io.StringIO()
    sink.close()
    sink.run(stream)
    events = [
        json.loads(line.split("\t", 1)[1]) for line in stream.getvalue().splitlines()
    ]
    assert any(event["type"] == "workflow_compiled" for event in events)
    assert not any(event["type"] == "worker_exit" for event in events)
    errors = [
        event["payload"]["message"]
        for event in events
        if event["type"] == "worker_error"
    ]
    assert errors == [str(exc.value)]
