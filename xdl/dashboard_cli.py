"""启动 XDL Dashboard 后端."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    commands = {"start", "status", "stop", "paths"}
    if args and not args[0].startswith("-") and args[0] not in commands:
        print("xdl-dashboard: expected options (see --help)", file=sys.stderr)
        return 2

    root = Path(__file__).resolve().parents[1]
    dashboard = root / "dashboard"
    checkout = (dashboard / "backend" / "go.mod").is_file()
    assets = Path(__file__).resolve().parent / "_dashboard"
    name = "xdl-dashboard.exe" if os.name == "nt" else "xdl-dashboard"
    bundled_binary = assets / "bin" / name
    bundled = bundled_binary.is_file()
    configured_binary = os.environ.get("XDL_DASHBOARD_BINARY")
    if configured_binary:
        binary = Path(configured_binary).absolute()
    else:
        binary = bundled_binary if bundled else dashboard / "bin" / name
    if not (configured_binary or checkout or bundled) or not (
        binary.is_file() and os.access(binary, os.X_OK)
    ):
        if args in (["-h"], ["--help"]):
            print("Usage: xdl-dashboard [options]")
            print("Build the Dashboard backend to list all launch options.")
            return 0
        print(f"xdl-dashboard: no executable backend at {binary}", file=sys.stderr)
        print(
            "Build from the XDL checkout:\n"
            f"  cd dashboard/backend && go build -o ../bin/{name} ./cmd/xdl-dashboard\n"
            "Or set XDL_DASHBOARD_BINARY to a prebuilt backend path.",
            file=sys.stderr,
        )
        return 1

    command = [str(binary)]
    if args and args[0] in commands:
        command.append(args.pop(0))
    command.append("-require-frontend")
    env = os.environ.copy()
    if bundled:
        command.extend(("-bundled-assets", str(assets)))
        env["XDL_DASHBOARD_PYTHON"] = sys.executable
    elif checkout:
        config = dashboard / "config.json"
        if not config.exists():
            config = dashboard / "config.example.json"
        command.extend(("-config", str(config)))
    if bundled or checkout:
        worker_root = assets if bundled else root
        python_path = env.get("PYTHONPATH")
        env["PYTHONPATH"] = os.pathsep.join(
            (str(worker_root), python_path) if python_path else (str(worker_root),)
        )
    command.extend(args)

    try:
        if os.name == "posix":
            os.execve(binary, command, env)
        with subprocess.Popen(command, env=env) as process:
            try:
                return process.wait()
            except KeyboardInterrupt:
                # Windows 控制台会同时向前台子进程发送 Ctrl+C.
                return process.wait()
    except OSError as exc:
        print(f"xdl-dashboard: failed to run {binary}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
