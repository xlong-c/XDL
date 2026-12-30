from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from .post_run_evaluation import PostRunEvaluationError, run_post_run_evaluation
from .project_env import ProjectEnvironmentError, load_project_environment


class RecordingSink:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    def emit(
        self, event_type: str, payload: dict[str, Any], reliable: bool = False
    ) -> None:
        self.events.append((event_type, payload))


def write_descriptor(
    project: Path, command: list[str], timeout_seconds: int = 30
) -> None:
    project.mkdir(parents=True, exist_ok=True)
    (project / "xdl.project.yaml").write_text(
        "post_run_evaluation:\n"
        "  enabled: true\n"
        f"  command: {command!r}\n"
        f"  timeout_seconds: {timeout_seconds}\n",
        encoding="utf-8",
    )


def test_post_run_evaluation_writes_report_with_run_environment(tmp_path: Path) -> None:
    project = tmp_path / "project"
    run_dir = tmp_path / "runs" / "run-1"
    run_dir.mkdir(parents=True)
    script = project / "evaluate.py"
    project.mkdir()
    script.write_text(
        "import json, os\n"
        "from pathlib import Path\n"
        "report = Path(os.environ['XDL_REPORT_DIR']) / 'evaluation.json'\n"
        "report.write_text(json.dumps({'run_dir': os.environ['XDL_RUN_DIR']}))\n",
        encoding="utf-8",
    )
    write_descriptor(project, [sys.executable, "evaluate.py"])
    sink = RecordingSink()

    run_post_run_evaluation(str(project), run_dir, sink)

    report = run_dir / "reports" / "evaluation.json"
    assert report.is_file()
    assert json.loads(report.read_text(encoding="utf-8"))["run_dir"] == str(
        run_dir.resolve()
    )
    assert (run_dir / "post_run_evaluation.log").is_file()
    assert [payload["state"] for _, payload in sink.events] == ["running", "completed"]


def test_post_run_evaluation_is_opt_in(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / "xdl.project.yaml").write_text(
        "post_run_evaluation:\n  command: [python, evaluate.py]\n",
        encoding="utf-8",
    )
    run_dir = tmp_path / "run"
    sink = RecordingSink()

    assert load_project_environment(project).post_run_evaluation is None
    run_post_run_evaluation(str(project), run_dir, sink)
    assert not (run_dir / "reports").exists()
    assert sink.events == []


@pytest.mark.parametrize(
    "descriptor",
    (
        "post_run_evaluation: true\n",
        "post_run_evaluation:\n  enabled: true\n  command: []\n",
        "post_run_evaluation:\n  enabled: true\n  command: [python]\n  timeout_seconds: 0\n",
        'post_run_evaluation:\n  enabled: true\n  command: ["bad\\u0000arg"]\n',
    ),
)
def test_invalid_post_run_evaluation_is_rejected(
    tmp_path: Path, descriptor: str
) -> None:
    (tmp_path / "xdl.project.yaml").write_text(descriptor, encoding="utf-8")
    with pytest.raises(ProjectEnvironmentError):
        load_project_environment(tmp_path)


def test_post_run_evaluation_failure_is_reported(tmp_path: Path) -> None:
    project = tmp_path / "project"
    write_descriptor(
        project,
        [sys.executable, "-c", "print('evaluation failed'); raise SystemExit(7)"],
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    sink = RecordingSink()

    with pytest.raises(PostRunEvaluationError, match="status 7"):
        run_post_run_evaluation(str(project), run_dir, sink)

    assert sink.events[-1][1]["reason"] == "nonzero_exit"
    assert "evaluation failed" in (run_dir / "post_run_evaluation.log").read_text(
        encoding="utf-8"
    )


def test_post_run_evaluation_timeout_is_reported(tmp_path: Path) -> None:
    project = tmp_path / "project"
    write_descriptor(project, [sys.executable, "-c", "import time; time.sleep(5)"], 1)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    sink = RecordingSink()

    with pytest.raises(PostRunEvaluationError, match="timed out"):
        run_post_run_evaluation(str(project), run_dir, sink)

    assert sink.events[-1][1]["reason"] == "timeout"


def test_post_run_evaluation_rejects_reports_file(tmp_path: Path) -> None:
    project = tmp_path / "project"
    write_descriptor(project, [sys.executable, "-c", "pass"])
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "reports").write_text("not a directory", encoding="utf-8")

    with pytest.raises(PostRunEvaluationError, match="reports output path"):
        run_post_run_evaluation(str(project), run_dir, RecordingSink())
