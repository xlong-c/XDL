#!/usr/bin/env python3
"""本地一键门禁: 按 .github/workflows/xdl-ci.yml 的顺序跑完全部静态检查与测试.

与 CI 四步逐字对齐 (ruff format --check . / ruff check . / python -m pyright xdl /
pytest <同款目录>), 任一步失败即以非零码退出, 让错误停在 push 之前.

解释器选择 (优先级由高到低):
    1. XDL_CI_PYTHON  显式指定的 Python 解释器路径.
    2. 仓库同款 conda 环境 C:/Users/starc/miniconda3/envs/xdl/python.exe (若存在).
    3. sys.executable 当前解释器.

pyright 会自动带 ``--pythonpath <解释器>``, 避免 torch stub 解析不全的假阳性.

Usage:
    python scripts/ci_check.py
    XDL_CI_PYTHON=/path/to/python python scripts/ci_check.py
    XDL_CI_SKIP_TESTS=1 python scripts/ci_check.py   # 只跑静态检查
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
CONDA_PYTHON = Path("C:/Users/starc/miniconda3/envs/xdl/python.exe")
TRUE_VALUES = {"1", "true", "yes", "on"}

# 与 xdl-ci.yml "Run CPU tests" 步骤保持一致.
PYTEST_TARGETS = [
    "tests/test_public_api.py",
    "tests/config",
    "tests/trainer",
    "tests/callbacks",
    "tests/diagnostics",
    "tests/utils",
    "tests/loss",
    "tests/metric",
    "tests/dataset",
    "tests/analysis",
    "tests/model",
    "tests/test_coremodel_logging.py",
    "tests/test_framework_fixes.py",
    "tests/test_trainer_device_transfer.py",
]


def resolve_python() -> Path:
    """按优先级解析要使用的 Python 解释器."""
    explicit = os.environ.get("XDL_CI_PYTHON", "").strip()
    if explicit:
        return Path(explicit)
    if CONDA_PYTHON.is_file():
        return CONDA_PYTHON
    return Path(sys.executable)


def run_step(python: Path, args: Sequence[str], title: str) -> bool:
    """执行单个门禁步骤, 返回是否通过."""
    command = [str(python), *args]
    print(f"\n=== {title} ===", flush=True)
    print("+ " + " ".join(command), flush=True)
    result = subprocess.run(command, cwd=REPO_ROOT, check=False)
    if result.returncode != 0:
        print(f"[FAIL] {title} (exit {result.returncode})", flush=True)
        return False
    print(f"[OK] {title}", flush=True)
    return True


def main() -> int:
    python = resolve_python()
    print(f"XDL CI 本地门禁 | 解释器: {python}", flush=True)

    steps: list[tuple[list[str], str]] = [
        (["-m", "ruff", "format", "--check", "."], "ruff format --check"),
        (["-m", "ruff", "check", "."], "ruff check"),
        (
            [
                "-m",
                "pyright",
                "--pythonpath",
                str(python),
                "xdl",
            ],
            "pyright",
        ),
    ]

    skip_tests = os.environ.get("XDL_CI_SKIP_TESTS", "").strip().lower() in TRUE_VALUES
    if not skip_tests:
        steps.append((["-m", "pytest", *PYTEST_TARGETS, "-q"], "pytest"))

    for args, title in steps:
        if not run_step(python, args, title):
            return 1

    print("\n全部门禁通过.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
