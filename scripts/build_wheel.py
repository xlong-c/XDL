#!/usr/bin/env python3
"""Build the XDL wheel package.

Usage:
    python scripts/build_wheel.py

Environment variables:
    XDL_BUILD_OUT_DIR: output directory, defaults to "dist".
    XDL_BUILD_CLEAN: set to "1" to remove build/ and *.egg-info first.
    XDL_BUILD_CLEAN_DIST: set to "1" with XDL_BUILD_CLEAN to remove output dir.
    XDL_BUILD_BACKEND: "auto", "build", or "pip"; defaults to "auto".
    XDL_BUILD_CHECK: set to "0" to skip basic wheel integrity checks.
    XDL_BUILD_DASHBOARD: set to "1" to bundle Dashboard on Linux x86_64.
"""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import shutil
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile
from pathlib import Path
from typing import Any, Iterable, List, Sequence, Set


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = "dist"
TRUE_VALUES = {"1", "true", "yes", "on"}
FALSE_VALUES = {"0", "false", "no", "off"}
DASHBOARD_ASSETS = Path("xdl/_dashboard")
DASHBOARD_BINARY = DASHBOARD_ASSETS / "bin/xdl-dashboard"
DASHBOARD_TAG = "py3-none-linux_x86_64"
# Dashboard has a standalone Go executable, not a Python extension module.
DASHBOARD_SETUP = """\
from setuptools import setup
from setuptools.command.bdist_wheel import bdist_wheel


class DashboardWheel(bdist_wheel):
    def finalize_options(self) -> None:
        super().finalize_options()
        self.root_is_pure = False

    def get_tag(self) -> tuple[str, str, str]:
        return "py3", "none", "linux_x86_64"


setup(cmdclass={"bdist_wheel": DashboardWheel}, include_package_data=True)
"""


def env_bool(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in TRUE_VALUES:
        return True
    if normalized in FALSE_VALUES:
        return False
    return default


def env_text(name: str, default: str) -> str:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    return value.strip()


def ensure_inside_repo(path: Path) -> None:
    resolved = path.resolve()
    root = REPO_ROOT.resolve()
    if resolved != root and root not in resolved.parents:
        raise RuntimeError(f"拒绝操作仓库外路径: {resolved}")


def remove_path(path: Path) -> None:
    ensure_inside_repo(path)
    if not path.exists():
        return
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()
    print(f"[build_wheel] removed {path.relative_to(REPO_ROOT)}")


def clean_artifacts(out_dir: Path) -> None:
    remove_path(REPO_ROOT / "build")
    for egg_info in REPO_ROOT.glob("*.egg-info"):
        remove_path(egg_info)
    if env_bool("XDL_BUILD_CLEAN_DIST", False):
        remove_path(out_dir)


def run_command(
    command: Sequence[str], cwd: Path, env: dict[str, str] | None = None
) -> None:
    printable = " ".join(command)
    print(f"[build_wheel] running: {printable}")
    subprocess.run(command, cwd=cwd, env=env, check=True)


def has_module(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def wheel_files(out_dir: Path) -> Set[Path]:
    if not out_dir.exists():
        return set()
    return {path.resolve() for path in out_dir.glob("*.whl")}


def choose_backend() -> str:
    backend = env_text("XDL_BUILD_BACKEND", "auto").lower()
    if backend not in {"auto", "build", "pip"}:
        raise RuntimeError("XDL_BUILD_BACKEND 只能是 auto、build 或 pip")
    if backend == "auto":
        return "build" if has_module("build") else "pip"
    return backend


def build_wheel(out_dir: Path, source_dir: Path = REPO_ROOT) -> None:
    backend = choose_backend()
    out_dir.mkdir(parents=True, exist_ok=True)

    if backend == "build":
        run_command(
            [
                sys.executable,
                "-m",
                "build",
                "--wheel",
                "--outdir",
                str(out_dir),
            ],
            source_dir,
        )
        return

    run_command(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            ".",
            "--no-deps",
            "--wheel-dir",
            str(out_dir),
        ],
        source_dir,
    )


def template_paths(catalog: dict[str, Any]) -> list[tuple[Path, Path]]:
    files = []
    for item in catalog["templates"]:
        for key, prefix, root in (
            ("definition", "templates", REPO_ROOT / "dashboard"),
            ("source_config", "config", REPO_ROOT),
        ):
            relative = Path(item[key])
            source = (root / relative).resolve()
            if (
                not relative.parts
                or relative.parts[0] != prefix
                or ".." in relative.parts
                or (root / prefix).resolve() not in source.parents
            ):
                raise RuntimeError(f"不支持随 wheel 分发的模板路径: {relative}")
            files.append((source, relative))
    return files


def stage_dashboard(source_dir: Path) -> None:
    dashboard = REPO_ROOT / "dashboard"
    frontend = dashboard / "frontend/dist"
    if not (frontend / "index.html").is_file():
        raise RuntimeError("缺少前端产物: cd dashboard/frontend && pnpm run build")

    shutil.copytree(
        REPO_ROOT / "xdl",
        source_dir / "xdl",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "_dashboard"),
    )
    for name in ("pyproject.toml", "README.md"):
        shutil.copy2(REPO_ROOT / name, source_dir)
    (source_dir / "setup.py").write_text(DASHBOARD_SETUP, encoding="utf-8")
    (source_dir / "MANIFEST.in").write_text(
        "recursive-include xdl/_dashboard *\n", encoding="utf-8"
    )

    assets = source_dir / DASHBOARD_ASSETS
    assets.mkdir(parents=True, exist_ok=True)
    shutil.copytree(frontend, assets / "frontend")
    shutil.copytree(
        dashboard / "worker",
        assets / "dashboard/worker",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "test_*", "conftest.py"),
    )
    catalog_path = dashboard / "templates/catalog.json"
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    for source, relative in [
        (catalog_path, Path("templates/catalog.json")),
        *template_paths(catalog),
    ]:
        target = assets / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)

    binary = source_dir / DASHBOARD_BINARY
    binary.parent.mkdir(parents=True, exist_ok=True)
    run_command(
        [
            "go",
            "build",
            "-trimpath",
            "-o",
            str(binary),
            "./cmd/xdl-dashboard",
        ],
        dashboard / "backend",
        {**os.environ, "CGO_ENABLED": "1", "GOOS": "linux", "GOARCH": "amd64"},
    )


def newest_wheel(paths: Iterable[Path]) -> Path:
    wheels = list(paths)
    if not wheels:
        raise RuntimeError("没有找到生成的 whl 文件")
    return max(wheels, key=lambda path: path.stat().st_mtime)


def inspect_wheel(wheel_path: Path, dashboard: bool = False) -> None:
    print(f"[build_wheel] checking: {wheel_path.name}")
    with zipfile.ZipFile(wheel_path) as archive:
        bad_file = archive.testzip()
        if bad_file is not None:
            raise RuntimeError(f"wheel 压缩包损坏: {bad_file}")

        names = set(archive.namelist())
        required_suffixes = [
            "xdl/__init__.py",
            "xdl/USAGE.md",
            "xdl/workflow/node_catalog.json",
            ".dist-info/METADATA",
            ".dist-info/WHEEL",
        ]
        missing: List[str] = []
        for suffix in required_suffixes:
            if not any(name.endswith(suffix) for name in names):
                missing.append(suffix)
        if missing:
            raise RuntimeError(f"wheel 缺少必要文件: {', '.join(missing)}")
        if dashboard:
            inspect_dashboard(archive, wheel_path)


def inspect_dashboard(archive: zipfile.ZipFile, wheel_path: Path) -> None:
    metadata = next(
        name for name in archive.namelist() if name.endswith(".dist-info/WHEEL")
    )
    metadata_lines = archive.read(metadata).decode().splitlines()
    if (
        not wheel_path.name.endswith(f"-{DASHBOARD_TAG}.whl")
        or f"Tag: {DASHBOARD_TAG}" not in metadata_lines
        or "Root-Is-Purelib: false" not in metadata_lines
    ):
        raise RuntimeError(f"Dashboard wheel 平台标记错误: {wheel_path.name}")

    def archive_name(relative: str) -> str:
        target = (DASHBOARD_ASSETS / relative).as_posix()
        names = set(archive.namelist())
        for name in names:
            if name == target or name.endswith(f"/{target}"):
                return name
        raise RuntimeError(f"Dashboard wheel 缺少文件: {relative}")

    catalog_path = archive_name("templates/catalog.json")
    catalog = json.loads(archive.read(catalog_path))
    for relative in (
        "frontend/index.html",
        "dashboard/worker/__init__.py",
        "dashboard/worker/train_worker.py",
        "dashboard/worker/workflow_cli.py",
        *(path for _, path in template_paths(catalog)),
    ):
        archive.getinfo(archive_name(relative))
    binary_path = archive_name("bin/xdl-dashboard")
    if not (archive.getinfo(binary_path).external_attr >> 16) & stat.S_IXUSR:
        raise RuntimeError("Dashboard 后端缺少可执行权限")
    with archive.open(binary_path) as binary:
        if binary.read(4) != b"\x7fELF":
            raise RuntimeError("Dashboard 后端不是 Linux ELF 文件")


def build_dashboard_wheel(out_dir: Path) -> Path:
    if sys.platform != "linux" or platform.machine() != "x86_64":
        raise RuntimeError("Dashboard wheel 当前仅支持在 Linux x86_64 上构建")
    with TemporaryDirectory(prefix="xdl-wheel-") as temp:
        staging = Path(temp)
        source = staging / "source"
        stage_dashboard(source)
        build_wheel(staging / "dist", source)
        wheel_path = newest_wheel(wheel_files(staging / "dist"))
        if env_bool("XDL_BUILD_CHECK", True):
            inspect_wheel(wheel_path, dashboard=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        return Path(shutil.copy2(wheel_path, out_dir))


def main() -> None:
    out_dir = (REPO_ROOT / env_text("XDL_BUILD_OUT_DIR", DEFAULT_OUT_DIR)).resolve()
    ensure_inside_repo(out_dir)

    if env_bool("XDL_BUILD_CLEAN", False):
        clean_artifacts(out_dir)

    if env_bool("XDL_BUILD_DASHBOARD"):
        wheel_path = build_dashboard_wheel(out_dir)
    else:
        before = wheel_files(out_dir)
        build_wheel(out_dir)
        after = wheel_files(out_dir)
        wheel_path = newest_wheel(after - before or after)
        if env_bool("XDL_BUILD_CHECK", True):
            inspect_wheel(wheel_path)

    print(f"[build_wheel] done: {wheel_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
