from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from .project_env import (
    ProjectEnvironmentError,
    apply_project_environment,
    load_project_environment,
)
from .workflow_cli import handle_request


def test_project_environment_rejects_invalid_fields(tmp_path: Path) -> None:
    descriptor = tmp_path / "xdl.project.yaml"
    for text in (
        "python_paths: [../outside]\n",
        "python_paths: [C:/absolute]\n",
        "python_paths: [src, 123]\n",
        "bootstrap_imports: [bad-module]\n",
        "bootstrap_imports: bootstrap\n",
    ):
        descriptor.write_text(text, encoding="utf-8")
        with pytest.raises(ProjectEnvironmentError):
            load_project_environment(tmp_path)


def test_describe_components_uses_project_bootstrap(tmp_path: Path) -> None:
    project = tmp_path / "project"
    package = project / "src" / "pkg"
    package.mkdir(parents=True)
    (package / "issue7_bootstrap.py").write_text(
        "from xdl.utils import registry\n"
        "class Issue7SyntheticModel:\n"
        "    def __init__(self, hidden_dim: int = 8) -> None:\n"
        "        self.hidden_dim = hidden_dim\n"
        'registry.MODEL_REGISTRY.register("Issue7SyntheticModel")(Issue7SyntheticModel)\n',
        encoding="utf-8",
    )
    (project / "xdl.project.yaml").write_text(
        "version: 1\n"
        "project_id: issue7\n"
        "name: Issue7\n"
        "python_paths:\n"
        "  - src/pkg\n"
        "bootstrap_imports:\n"
        "  - issue7_bootstrap\n",
        encoding="utf-8",
    )
    catalog = json.loads(
        Path(__import__("xdl.workflow.catalog", fromlist=["CATALOG_FILENAME"]).__file__)
        .with_name("node_catalog.json")
        .read_text(encoding="utf-8")
    )
    model = next(kind for kind in catalog["kinds"] if kind["kind"] == "model")
    model["targets"] = [{"target": "registry:Issue7SyntheticModel", "label": "Issue7"}]
    catalog["kinds"] = [model]
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(json.dumps(catalog), encoding="utf-8")

    sys.modules.pop("issue7_bootstrap", None)
    try:
        result = handle_request(
            {
                "action": "describe_components",
                "options": {
                    "project_root": str(project),
                    "catalog_path": str(catalog_path),
                },
            }
        )
        assert result["ok"] is True
        components = result["components"]
        assert len(components) == 1
        assert components[0]["available"] is True
        assert components[0]["parameters"][0]["name"] == "hidden_dim"
        assert "issue7_bootstrap" in sys.modules
        assert str(package.resolve()) in sys.path
    finally:
        sys.modules.pop("issue7_bootstrap", None)
        if str(package.resolve()) in sys.path:
            sys.path.remove(str(package.resolve()))


def test_apply_project_environment_is_opt_in(tmp_path: Path) -> None:
    assert apply_project_environment(tmp_path).bootstrap_imports == ()
