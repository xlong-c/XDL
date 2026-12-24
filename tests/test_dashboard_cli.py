import os
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from xdl import dashboard_cli


def test_reports_missing_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    binary = tmp_path / "missing"
    monkeypatch.setenv("XDL_DASHBOARD_BINARY", str(binary))

    assert dashboard_cli.main([]) == 1
    error = capsys.readouterr().err
    assert str(binary) in error
    assert "go build" in error


def test_launches_from_another_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    binary = tmp_path / "prebuilt"
    binary.touch(mode=0o755)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDL_DASHBOARD_BINARY", binary.name)
    monkeypatch.setenv("PYTHONPATH", "existing")
    root = Path(dashboard_cli.__file__).resolve().parents[1]
    args = ["--config", "custom.json", "--port", "8766"]

    if os.name == "posix":
        launcher = MagicMock(side_effect=OSError("test"))
        monkeypatch.setattr(os, "execve", launcher)
        assert dashboard_cli.main(args) == 1
        executable, command, env = launcher.call_args.args
        assert executable == binary
    else:
        launcher = MagicMock()
        launcher.return_value.__enter__.return_value.wait.return_value = 7
        monkeypatch.setattr(dashboard_cli.subprocess, "Popen", launcher)
        assert dashboard_cli.main(args) == 7
        (command,) = launcher.call_args.args
        env = launcher.call_args.kwargs["env"]

    assert command[:3] == [str(binary), "-require-frontend", "-config"]
    assert Path(command[3]).parent == root / "dashboard"
    assert command[4:] == args
    assert env["PYTHONPATH"].split(os.pathsep) == [str(root), "existing"]


def test_launches_wheel_assets_without_checkout_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = tmp_path / "site-packages" / "xdl"
    assets = package / "_dashboard"
    name = "xdl-dashboard.exe" if os.name == "nt" else "xdl-dashboard"
    binary = assets / "bin" / name
    binary.parent.mkdir(parents=True)
    binary.touch(mode=0o755)
    monkeypatch.setattr(dashboard_cli, "__file__", str(package / "dashboard_cli.py"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("XDL_DASHBOARD_BINARY", raising=False)
    monkeypatch.setenv("PYTHONPATH", "existing")

    if os.name == "posix":
        launcher = MagicMock(side_effect=OSError("test"))
        monkeypatch.setattr(os, "execve", launcher)
        assert dashboard_cli.main(["status", "--port", "8766"]) == 1
        _, command, env = launcher.call_args.args
    else:
        launcher = MagicMock()
        launcher.return_value.__enter__.return_value.wait.return_value = 0
        monkeypatch.setattr(dashboard_cli.subprocess, "Popen", launcher)
        assert dashboard_cli.main(["status", "--port", "8766"]) == 0
        (command,) = launcher.call_args.args
        env = launcher.call_args.kwargs["env"]

    assert command[:5] == [
        str(binary),
        "status",
        "-require-frontend",
        "-bundled-assets",
        str(assets),
    ]
    assert "-config" not in command
    assert command[-2:] == ["--port", "8766"]
    assert env["XDL_DASHBOARD_PYTHON"] == os.fspath(Path(dashboard_cli.sys.executable))
    assert env["PYTHONPATH"].split(os.pathsep) == [str(assets), "existing"]
