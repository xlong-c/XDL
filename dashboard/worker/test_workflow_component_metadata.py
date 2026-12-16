"""组件元数据协议验收."""

import json
from pathlib import Path

import pytest

import xdl.workflow.catalog as catalog_module

from .workflow_cli import handle_request


def test_describe_components_uses_configured_catalog(tmp_path: Path) -> None:
    catalog = json.loads(
        Path(catalog_module.__file__)
        .with_name(catalog_module.CATALOG_FILENAME)
        .read_text()
    )
    model = next(kind for kind in catalog["kinds"] if kind["kind"] == "model")
    model["targets"] = [
        target for target in model["targets"] if target["target"] == "registry:resnet18"
    ]
    model["targets"].append(dict(model["targets"][0], target="registry:NotInstalled"))
    catalog["kinds"] = [model]
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(catalog), encoding="utf-8")
    result = handle_request(
        {"action": "describe_components", "options": {"catalog_path": str(path)}}
    )
    component, missing = result["components"]
    assert component["available"] is True
    assert component["parameters"][0] == {
        "name": "num_classes",
        "kind": "positional_or_keyword",
        "required": False,
        "annotation": "int",
        "has_default": True,
        "default": 1000,
    }
    assert missing == {
        "kind": "model",
        "target": "registry:NotInstalled",
        "source": "registry",
        "available": False,
    }


def test_describe_callback_components_without_instantiating(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace

    from xdl.callbacks import Callback
    from xdl.workflow import load_catalog

    import dashboard.worker.workflow_component_metadata as metadata

    class NoInstantiateCallback(Callback):
        def __init__(self, enabled: bool = False) -> None:
            raise AssertionError("metadata inspection must not instantiate callbacks")

    catalog = load_catalog()
    callback_kind = catalog.kind("callback")
    assert callback_kind is not None
    callback_targets = {target.target for target in callback_kind.targets}
    assert callback_targets == {"registry:Timer", "registry:LearningRateMonitor"}
    callback_only = replace(catalog, kinds={"callback": callback_kind}, step_kinds={})
    actual = metadata.describe_components(callback_only)
    assert {entry["target"] for entry in actual} == callback_targets
    assert all(entry["kind"] == "callback" and entry["available"] for entry in actual)
    assert all(
        any(param["name"] == "verbose" for param in entry["parameters"])
        for entry in actual
    )
    monkeypatch.setattr(
        metadata, "resolve_target_component", lambda kind, target: NoInstantiateCallback
    )

    entries = metadata.describe_components(callback_only)

    assert {entry["target"] for entry in entries} == callback_targets
    assert all(entry["available"] for entry in entries)
    assert all(entry["parameters"][0]["name"] == "enabled" for entry in entries)
