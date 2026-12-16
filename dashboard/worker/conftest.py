"""Shared fixtures for dashboard worker workflow tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_FIXTURES = REPO_ROOT / "dashboard" / "templates" / "workflows"


def load_workflow(name: str) -> Dict[str, Any]:
    """读取共享工作流 fixture."""
    path = WORKFLOW_FIXTURES / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def cifar_workflow() -> Dict[str, Any]:
    """标准 CIFAR-10 schema-v1 图."""
    return load_workflow("cifar10-demo")


@pytest.fixture
def cpu_workflow() -> Dict[str, Any]:
    """CPU 冒烟 schema-v1 图."""
    return load_workflow("synthetic-cpu-demo")


@pytest.fixture
def dag_workflow() -> Dict[str, Any]:
    """dag-runtime 分支合并图."""
    return load_workflow("dag-runtime-demo")


def add_workflow_callbacks(payload: Dict[str, Any]) -> None:
    """附加两个回调, 输入顺序和节点 ID 顺序相反."""
    for node_id, target, params in (
        ("z-timer", "registry:Timer", {}),
        ("a-lr", "registry:LearningRateMonitor", {"logging_interval": "step"}),
    ):
        payload["nodes"].append(
            {"id": node_id, "kind": "callback", "target": target, "params": params}
        )
        payload["edges"].append(
            {
                "id": f"e-{node_id}",
                "from": {"node": "trainer", "port": "run"},
                "to": {"node": node_id, "port": "run"},
            }
        )
