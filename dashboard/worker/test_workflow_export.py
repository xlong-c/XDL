"""C05-C08: Python 导出包结构与可运行性 (运行部分由验收脚本执行)."""

from __future__ import annotations

import json
from pathlib import Path

from dashboard.worker.workflow_export import ExportOptions, export_workflow

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "dashboard" / "templates" / "workflows"


def load_fixture(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def test_standard_export_contains_portable_entrypoint_and_config(
    tmp_path: Path,
) -> None:
    result = export_workflow(
        load_fixture("synthetic-cpu-demo.json"),
        ExportOptions(output_dir=str(tmp_path / "pkg"), mode="standard"),
    )
    assert result.ok, result.issues
    package = Path(result.package_dir)
    files = {item.path for item in result.files}
    assert {
        "train.py",
        "config.yaml",
        "workflow.json",
        "requirements.txt",
        "manifest.json",
        "README.md",
    } <= files
    entrypoint = (package / "train.py").read_text(encoding="utf-8")
    assert "setup_from_yaml" in entrypoint
    assert "Path(__file__).resolve().parent" in entrypoint
    assert "import dashboard" not in entrypoint
    assert "http://" not in entrypoint
    config = (package / "config.yaml").read_text(encoding="utf-8")
    assert "output_dir: ./outputs" in config
    assert "save_last: true" in config


def test_dag_export_uses_workflow_executor_and_rejects_expanded(tmp_path: Path) -> None:
    snapshot = load_fixture("atomic-nodes-cpu-demo.json")
    result = export_workflow(
        snapshot, ExportOptions(output_dir=str(tmp_path / "dag"), mode="standard")
    )
    assert result.ok, result.issues
    entrypoint = (Path(result.package_dir) / "train.py").read_text(encoding="utf-8")
    assert "WorkflowExecutor" in entrypoint
    assert "parse_snapshot" in entrypoint
    assert "workflow.json" in entrypoint

    rejected = export_workflow(
        snapshot, ExportOptions(output_dir=str(tmp_path / "expanded"), mode="expanded")
    )
    assert not rejected.ok
    assert rejected.issues[0]["code"] == "unsupported_export"
    assert not (tmp_path / "expanded").exists()


def test_expanded_export_names_components_and_training_loop(tmp_path: Path) -> None:
    result = export_workflow(
        load_fixture("synthetic-cpu-demo.json"),
        ExportOptions(output_dir=str(tmp_path / "expanded"), mode="expanded"),
    )
    assert result.ok, result.issues
    entrypoint = (Path(result.package_dir) / "train.py").read_text(encoding="utf-8")
    for name in (
        "setup.model",
        "setup.train_loader",
        "setup.optimizer",
        "setup.loss_fn",
        "optimizer.step()",
        "loss.backward()",
    ):
        assert name in entrypoint
    assert "config.bundle.yaml" in {item.path for item in result.files}


def test_dry_run_and_version_conflict_do_not_overwrite(tmp_path: Path) -> None:
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "train.py").write_text("original", encoding="utf-8")
    result = export_workflow(
        load_fixture("synthetic-cpu-demo.json"),
        ExportOptions(output_dir=str(package), mode="standard", dry_run=True),
    )
    assert result.ok and result.dry_run
    assert (package / "train.py").read_text(encoding="utf-8") == "original"
    assert not (package / "config.yaml").exists()

    written = export_workflow(
        load_fixture("synthetic-cpu-demo.json"),
        ExportOptions(output_dir=str(package), mode="standard"),
    )
    assert written.ok and written.version == 2
    assert written.package_dir.endswith("pkg-2")
    assert (package / "train.py").read_text(encoding="utf-8") == "original"
    assert (Path(written.package_dir) / "train.py").exists()


def test_json_export_is_canonical_and_hash_matches_manifest(tmp_path: Path) -> None:
    result = export_workflow(
        load_fixture("synthetic-cpu-demo.json"),
        ExportOptions(output_dir=str(tmp_path / "json"), mode="json"),
    )
    assert result.ok, result.issues
    manifest = json.loads(
        (Path(result.package_dir) / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["snapshot_hash"] == result.snapshot_hash
    assert result.entrypoint == "workflow.json"
    assert (
        json.loads(
            (Path(result.package_dir) / "workflow.json").read_text(encoding="utf-8")
        )["node_graph_version"]
        == 2
    )
