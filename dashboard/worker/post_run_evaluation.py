"""Run an explicitly enabled project evaluation command after training."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Optional

from .event_sink import EventSink
from .project_env import ProjectEnvironmentError, load_project_environment


class PostRunEvaluationError(RuntimeError):
    """Configured post-run evaluation could not complete successfully."""


def run_post_run_evaluation(
    project_root: Optional[str], run_dir: Path, event_sink: EventSink
) -> None:
    """Run the project hook without a shell and expose its report directory."""
    if not project_root:
        return
    try:
        hook = load_project_environment(project_root).post_run_evaluation
    except ProjectEnvironmentError as exc:
        raise PostRunEvaluationError(str(exc)) from exc
    if hook is None:
        return

    reports_dir = run_dir / "reports"
    try:
        if reports_dir.is_symlink():
            raise PostRunEvaluationError("reports output path must be a real directory")
        if reports_dir.exists():
            if not reports_dir.is_dir():
                raise PostRunEvaluationError(
                    "reports output path must be a real directory"
                )
        else:
            reports_dir.mkdir(parents=True)
    except OSError as exc:
        raise PostRunEvaluationError(
            f"cannot prepare reports directory: {exc}"
        ) from exc

    environment = os.environ.copy()
    environment["XDL_RUN_DIR"] = str(run_dir.resolve())
    environment["XDL_REPORT_DIR"] = str(reports_dir.resolve())
    log_path = run_dir / "post_run_evaluation.log"
    if log_path.is_symlink() or log_path.is_dir():
        raise PostRunEvaluationError(
            "post-run evaluation log path must be a regular file"
        )
    started = time.monotonic()
    event_sink.emit(
        "post_run_evaluation",
        {"state": "running"},
        reliable=True,
    )
    try:
        with log_path.open("wb") as log:
            result = subprocess.run(
                list(hook.command),
                cwd=project_root,
                env=environment,
                check=False,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=hook.timeout_seconds,
            )
    except subprocess.TimeoutExpired as exc:
        elapsed = time.monotonic() - started
        event_sink.emit(
            "post_run_evaluation",
            {
                "state": "failed",
                "reason": "timeout",
                "elapsed_seconds": elapsed,
                "log_path": str(log_path),
            },
            reliable=True,
        )
        raise PostRunEvaluationError(
            f"post-run evaluation timed out after {hook.timeout_seconds} seconds"
        ) from exc
    except OSError as exc:
        elapsed = time.monotonic() - started
        event_sink.emit(
            "post_run_evaluation",
            {
                "state": "failed",
                "reason": "start_failed",
                "elapsed_seconds": elapsed,
                "log_path": str(log_path),
            },
            reliable=True,
        )
        raise PostRunEvaluationError(
            f"cannot start post-run evaluation: {exc}"
        ) from exc

    elapsed = time.monotonic() - started
    if result.returncode != 0:
        event_sink.emit(
            "post_run_evaluation",
            {
                "state": "failed",
                "reason": "nonzero_exit",
                "exit_code": result.returncode,
                "elapsed_seconds": elapsed,
                "log_path": str(log_path),
            },
            reliable=True,
        )
        raise PostRunEvaluationError(
            f"post-run evaluation exited with status {result.returncode}"
        )
    event_sink.emit(
        "post_run_evaluation",
        {"state": "completed", "elapsed_seconds": elapsed},
        reliable=True,
    )
