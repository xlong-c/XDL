"""C01-C05: JSON/YAML 导入与生效值差异."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from dashboard.worker.workflow_import import import_json, import_yaml

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "dashboard" / "templates" / "workflows"


def load_fixture(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def test_json_v1_converts_to_v2_with_positions_and_model_fanout() -> None:
    source = load_fixture("synthetic-cpu-demo.json")
    before = copy.deepcopy(source)
    result = import_json(source)
    assert result.ok, result.issues
    assert source == before
    snapshot = result.snapshot
    assert snapshot["node_graph_version"] == 2
    assert len(snapshot["nodes"]) == 6
    assert len(snapshot["edges"]) == 6
    assert all("params" not in node for node in snapshot["nodes"])
    assert all(
        node["type"] and isinstance(node["fields"], dict) for node in snapshot["nodes"]
    )
    model = next(
        node for node in snapshot["nodes"] if node["type"] == "model.construct"
    )
    assert model["position"] == {"x": 40.0, "y": 300.0}
    fanout = [
        edge
        for edge in snapshot["edges"]
        if edge["from"]["node"] == model["id"] and edge["from"]["port"] == "module"
    ]
    assert {edge["to"]["port"] for edge in fanout} == {"model", "model"}
    assert any(edge["to"]["node"] == "trainer" for edge in fanout)
    assert any(edge["to"]["node"] == "opt" for edge in fanout)


def test_atomic_roundtrip_keeps_topology_and_rejects_bad_fields() -> None:
    source = load_fixture("atomic-nodes-cpu-demo.json")
    result = import_json(source)
    assert result.ok, result.issues
    snapshot = result.snapshot
    assert len(snapshot["nodes"]) == len(source["nodes"])
    metric = next(
        node for node in snapshot["nodes"] if node["type"] == "metric.construct"
    )
    assert metric["id"] == "metric"

    cases = []
    unknown_type = copy.deepcopy(source)
    unknown_type["nodes"][0]["type"] = "future.unknown"
    cases.append((unknown_type, "nodes"))
    bad_version = copy.deepcopy(source)
    bad_version["nodes"][0]["version"] = 99
    cases.append((bad_version, "nodes"))
    missing_target = copy.deepcopy(source)
    del missing_target["nodes"][1]["implementation"]["target"]
    cases.append((missing_target, "nodes"))
    for payload, path in cases:
        broken = import_json(payload)
        assert not broken.ok
        assert broken.issues
        assert any(path in str(issue.get("path", "")) for issue in broken.issues)


def test_yaml_import_maps_transforms_loaders_and_scheduler() -> None:
    result = import_yaml(ROOT / "config" / "vgg_cifar10_dashboard_demo.yaml")
    assert result.ok, result.issues
    snapshot = result.snapshot
    nodes = {(node["type"], node["id"]): node for node in snapshot["nodes"]}
    transforms = [
        node for node in snapshot["nodes"] if node["type"] == "data.transform"
    ]
    assert [node["implementation"]["target"] for node in transforms] == [
        "torchvision.transforms:ToTensor",
        "torchvision.transforms:Normalize",
        "torchvision.transforms:ToTensor",
        "torchvision.transforms:Normalize",
    ]
    loaders = [node for node in snapshot["nodes"] if node["type"] == "data.batch"]
    assert {node["fields"]["batch_size"]["value"] for node in loaders} == {64}
    scheduler = next(
        node for node in snapshot["nodes"] if node["type"] == "schedule.construct"
    )
    assert scheduler["implementation"]["target"] == "torch.optim.lr_scheduler:StepLR"
    optimizer = next(
        node for node in snapshot["nodes"] if node["type"] == "optim.construct"
    )
    assert optimizer["fields"]["lr"]["value"] == 0.01
    dataset_edges = [
        edge for edge in snapshot["edges"] if edge["to"]["node"].startswith("dataset")
    ]
    assert len(dataset_edges) == 2
    assert not result.differences
    assert any("logging" in item for item in result.unsupported)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("trainer:\n  max_epochs: [unclosed\n", "invalid_yaml"),
        ("trainer:\n  max_epochs: 1\n  unexpected_key: 2\n", "invalid_yaml"),
        ("trainer:\n  max_epochs: ${missing.value}\n", "invalid_yaml"),
        ("trainer:\n  max_epochs: fast\n", "invalid_yaml"),
    ],
)
def test_yaml_errors_are_located(text: str, expected: str) -> None:
    result = import_yaml(text)
    assert not result.ok
    assert any(issue["code"] == expected for issue in result.issues)
    assert any(issue.get("path") for issue in result.issues)


def test_yaml_unknown_key_is_not_silently_dropped() -> None:
    text = """
trainer:
  max_epochs: 1
  batch_size: 4
  mystery: 3
model:
  target: registry:simple_mlp
  params: {input_size: 4, hidden_size: 8, num_classes: 2}
train_dataset:
  target: registry:SyntheticClassificationDataset
  params: {num_samples: 8, input_shape: [4], num_classes: 2}
train_dataloader:
  params: {batch_size: 4}
loss:
  - target: torch.nn:CrossEntropyLoss
optimization:
  optimizer:
    target: torch.optim:Adam
    params: {lr: 0.01}
"""
    result = import_yaml(text)
    assert not result.ok
    assert any("mystery" in issue["message"] for issue in result.issues)
