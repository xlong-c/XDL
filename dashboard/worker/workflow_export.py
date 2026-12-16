"""Python / JSON 导出: 生成不依赖 Dashboard 服务的可运行训练包.

标准包使用 ``setup_from_yaml``; DAG 包使用 ``WorkflowExecutor.build_setup``.
展开式包把组件构造和训练循环写进 ``train.py``, 便于审计每一步.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from omegaconf import OmegaConf

from .workflow_compiler import CompileOptions, compile_workflow
from .workflow_import import convert_v1_to_v2
from .workflow_model import COMPILER_VERSION

STANDARD_ENTRYPOINT = "train.py"


@dataclass(frozen=True)
class ExportOptions:
    output_dir: str
    mode: str = "standard"  # standard | expanded | json
    overwrite: bool = False
    dry_run: bool = False
    data_root: Optional[str] = None
    project_root: Optional[str] = None
    catalog_path: Optional[str] = None
    system_overrides: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class ExportFile:
    path: str
    sha256: str
    size: int

    def as_dict(self) -> Dict[str, Any]:
        return {"path": self.path, "sha256": self.sha256, "size": self.size}


@dataclass
class ExportResult:
    ok: bool
    mode: str
    package_dir: str = ""
    entrypoint: str = ""
    files: List[ExportFile] = field(default_factory=list)
    issues: List[Dict[str, Any]] = field(default_factory=list)
    execution_profile: str = ""
    snapshot_hash: str = ""
    dry_run: bool = False
    version: int = 1
    preview: Dict[str, str] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "mode": self.mode,
            "package_dir": self.package_dir,
            "entrypoint": self.entrypoint,
            "files": [item.as_dict() for item in self.files],
            "issues": self.issues,
            "execution_profile": self.execution_profile,
            "snapshot_hash": self.snapshot_hash,
            "dry_run": self.dry_run,
            "version": self.version,
            "preview": self.preview,
        }


def export_workflow(payload: Any, options: ExportOptions) -> ExportResult:
    """导出一份工作流快照."""
    if options.mode not in {"standard", "expanded", "json"}:
        return ExportResult(
            ok=False,
            mode=options.mode,
            issues=[_issue("unsupported_mode", f"不支持的导出模式 {options.mode!r}")],
        )
    compile_result = compile_workflow(
        payload,
        CompileOptions(
            data_root=options.data_root,
            project_root=options.project_root,
            system_overrides=options.system_overrides,
            catalog_path=options.catalog_path,
        ),
    )
    if not compile_result.ok:
        return ExportResult(
            ok=False,
            mode=options.mode,
            issues=[issue.as_dict() for issue in compile_result.issues],
            execution_profile=compile_result.execution_profile,
        )
    profile = compile_result.execution_profile
    if options.mode == "expanded" and profile != "schema-v1":
        return ExportResult(
            ok=False,
            mode=options.mode,
            issues=[
                _issue(
                    "unsupported_export",
                    "展开式 Python 导出只支持 schema-v1 标准图; 请选择标准包导出 DAG",
                    path="mode",
                )
            ],
            execution_profile=profile,
        )

    try:
        snapshot = _decode_snapshot(payload)
    except ValueError as exc:
        return ExportResult(
            ok=False,
            mode=options.mode,
            issues=[_issue("invalid_snapshot", str(exc))],
            execution_profile=profile,
        )
    export_payload = payload
    if snapshot.get("node_graph_version", 1) != 2:
        export_payload = convert_v1_to_v2(snapshot)
        snapshot = export_payload
    snapshot_hash = _snapshot_hash(snapshot)
    target, version = _resolve_version(Path(options.output_dir), options.overwrite)
    contents: Dict[str, bytes] = {}
    entrypoint = ""

    if options.mode == "json":
        contents["workflow.json"] = _canonical_snapshot_bytes(export_payload)
        contents["workflow.export.json"] = json.dumps(
            {
                "compiler_version": COMPILER_VERSION,
                "execution_profile": profile,
                "snapshot_hash": snapshot_hash,
            },
            ensure_ascii=False,
            indent=2,
        ).encode("utf-8")
        entrypoint = "workflow.json"
    elif options.mode == "expanded":
        config = dict(compile_result.config or {})
        contents["config.bundle.yaml"] = OmegaConf.to_yaml(
            OmegaConf.create(config), resolve=False
        ).encode("utf-8")
        contents[STANDARD_ENTRYPOINT] = _expanded_entrypoint(snapshot, config).encode(
            "utf-8"
        )
        contents["workflow.json"] = _canonical_snapshot_bytes(export_payload)
        entrypoint = STANDARD_ENTRYPOINT
    elif profile == "schema-v1":
        config = _portable_config(dict(compile_result.config or {}))
        contents["config.yaml"] = OmegaConf.to_yaml(
            OmegaConf.create(config), resolve=False
        ).encode("utf-8")
        contents[STANDARD_ENTRYPOINT] = _standard_entrypoint().encode("utf-8")
        contents["workflow.json"] = _canonical_snapshot_bytes(export_payload)
        entrypoint = STANDARD_ENTRYPOINT
    else:
        contents["workflow.json"] = _canonical_snapshot_bytes(export_payload)
        contents[STANDARD_ENTRYPOINT] = _dag_entrypoint().encode("utf-8")
        entrypoint = STANDARD_ENTRYPOINT

    contents["requirements.txt"] = _requirements(snapshot).encode("utf-8")
    contents["README.md"] = _readme(snapshot, profile, options.mode, entrypoint).encode(
        "utf-8"
    )
    manifest = {
        "compiler_version": COMPILER_VERSION,
        "execution_profile": profile,
        "snapshot_hash": snapshot_hash,
        "mode": options.mode,
        "entrypoint": entrypoint,
        "files": sorted(contents),
    }
    contents["manifest.json"] = json.dumps(
        manifest, ensure_ascii=False, indent=2
    ).encode("utf-8")

    files = [_file_entry(name, data) for name, data in sorted(contents.items())]
    result = ExportResult(
        ok=True,
        mode=options.mode,
        package_dir=str(target),
        entrypoint=entrypoint,
        files=files,
        execution_profile=profile,
        snapshot_hash=snapshot_hash,
        dry_run=options.dry_run,
        version=version,
        preview={
            name: data.decode("utf-8", errors="replace")
            for name, data in contents.items()
            if name.endswith((".py", ".yaml", ".yml", ".json", ".md", ".txt"))
        }
        if options.dry_run
        else {},
    )
    if options.dry_run:
        return result
    target.mkdir(parents=True, exist_ok=True)
    for name, data in contents.items():
        destination = target / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
    return result


def _portable_config(config: Dict[str, Any]) -> Dict[str, Any]:
    omega = OmegaConf.create(config)
    OmegaConf.update(omega, "runtime.output_dir", "./outputs", merge=False)
    OmegaConf.update(omega, "runtime.device", "cpu", merge=False)
    OmegaConf.update(omega, "checkpoint.dirpath", "./outputs/checkpoints", merge=False)
    OmegaConf.update(omega, "checkpoint.save_last", True, merge=False)
    OmegaConf.update(omega, "logging.log_dir", "./outputs/logs", merge=False)
    OmegaConf.update(omega, "logging.enable_console", True, merge=False)
    return OmegaConf.to_container(omega, resolve=False)


def _standard_entrypoint() -> str:
    return '''"""Standalone XDL training entrypoint. No Dashboard service required."""
from pathlib import Path
import os

BASE = Path(__file__).resolve().parent
os.chdir(BASE)

from xdl.config import setup_from_yaml
from xdl.trainer import Trainer

setup = setup_from_yaml(BASE / "config.yaml")
trainer = Trainer.from_setup(setup)
trainer.fit(setup.create_model(), setup.train_loader, setup.val_loader)
'''


def _dag_entrypoint() -> str:
    return '''"""Standalone XDL DAG runtime entrypoint. No Dashboard service required."""
from pathlib import Path
import json
import os

BASE = Path(__file__).resolve().parent
os.chdir(BASE)

from xdl.trainer import Trainer
from xdl.workflow.executor import WorkflowExecutor
from xdl.workflow.ir import parse_snapshot

snapshot = parse_snapshot(json.loads((BASE / "workflow.json").read_text(encoding="utf-8")))
setup = WorkflowExecutor().build_setup(
    snapshot,
    system_overrides={
        "runtime.output_dir": str(BASE / "outputs"),
        "runtime.device": "cpu",
        "checkpoint.dirpath": str(BASE / "outputs" / "checkpoints"),
        "checkpoint.save_last": True,
    },
)
trainer = Trainer.from_setup(setup)
trainer.fit(setup.create_model(), setup.train_loader, setup.val_loader)
'''


def _expanded_entrypoint(snapshot: Mapping[str, Any], config: Mapping[str, Any]) -> str:
    lines = [
        '"""Expanded XDL training loop: components and optimizer step are explicit."""',
        "from pathlib import Path",
        "import os",
        "import torch",
        "",
        "BASE = Path(__file__).resolve().parent",
        "os.chdir(BASE)",
        "",
        "from xdl.config import setup_from_yaml",
        "",
        "# 组件来源: " + _component_summary(snapshot),
        'setup = setup_from_yaml(BASE / "config.bundle.yaml")',
        "model = setup.model",
        "train_loader = setup.train_loader",
        "optimizer = setup.optimizer",
        "loss_fn = setup.loss_fn",
        'epochs = getattr(setup.trainer, "max_epochs", 1)',
        "",
        'outputs = BASE / "outputs"',
        '(outputs / "checkpoints").mkdir(parents=True, exist_ok=True)',
        "step = 0",
        "for epoch in range(1, epochs + 1):",
        "    for batch in train_loader:",
        "        optimizer.zero_grad()",
        "        if isinstance(batch, dict):",
        '            inputs = {key: value for key, value in batch.items() if key != "target"}',
        '            targets = batch["target"]',
        "            logits = model(**inputs)",
        "        else:",
        "            inputs, targets = batch",
        "            logits = model(inputs)",
        "        loss = loss_fn(logits, targets)",
        "        loss.backward()",
        "        optimizer.step()",
        "        step += 1",
        '        print(f"epoch {epoch} step {step} loss {float(loss.detach()):.6f}", flush=True)',
        'torch.save(model.state_dict(), outputs / "model.pt")',
        'print(f"finished {step} steps", flush=True)',
        "",
    ]
    return "\n".join(lines)


def _component_summary(snapshot: Mapping[str, Any]) -> str:
    parts = []
    for node in snapshot.get("nodes") or []:
        if not isinstance(node, Mapping):
            continue
        target = (node.get("implementation") or {}).get("target") or node.get("target")
        if target:
            parts.append(str(target))
    return ", ".join(parts)


def _requirements(snapshot: Mapping[str, Any]) -> str:
    targets = _component_summary(snapshot)
    lines = ["xdl", "torch", "omegaconf"]
    if "torchvision" in targets:
        lines.append("torchvision")
    if "wandb" in targets:
        lines.append("wandb")
    return "\n".join(lines) + "\n"


def _readme(
    snapshot: Mapping[str, Any], profile: str, mode: str, entrypoint: str
) -> str:
    name = snapshot.get("name") or "workflow"
    return f"""# {name}

Generated by XDL Dashboard. This package is standalone: it does not require the
Dashboard service, its database, or its project directory.

- execution profile: `{profile}`
- export mode: `{mode}`
- entrypoint: `{entrypoint}`

Run:

```bash
pip install -r requirements.txt
python {entrypoint}
```

The entrypoint changes to the package directory first, so it can be started from
any working directory. Training outputs and checkpoints are written under
`outputs/`.
"""


def _decode_snapshot(payload: Any) -> Dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise ValueError("snapshot 必须是对象")
    return dict(payload)


def _snapshot_hash(snapshot: Mapping[str, Any]) -> str:
    data = json.dumps(
        snapshot, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _canonical_snapshot_bytes(payload: Any) -> bytes:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True).encode(
        "utf-8"
    )


def _resolve_version(target: Path, overwrite: bool) -> tuple[Path, int]:
    if overwrite or not target.exists() or not any(target.iterdir()):
        return target, 1
    version = 2
    while True:
        candidate = target.with_name(f"{target.name}-{version}")
        if not candidate.exists():
            return candidate, version
        version += 1


def _file_entry(name: str, data: bytes) -> ExportFile:
    return ExportFile(
        path=name, sha256=hashlib.sha256(data).hexdigest(), size=len(data)
    )


def _issue(code: str, message: str, *, path: str = "") -> Dict[str, Any]:
    return {"code": code, "level": "error", "message": message, "path": path}


__all__ = [
    "ExportFile",
    "ExportOptions",
    "ExportResult",
    "export_workflow",
]
