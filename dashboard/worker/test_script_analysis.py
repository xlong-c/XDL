"""C09-C14: 已有 Python 脚本静态分析."""

from __future__ import annotations

from pathlib import Path

from dashboard.worker.script_analysis import analyze_script

SCRIPT_X = """from xdl.config import setup_from_yaml
from xdl.trainer import Trainer

setup = setup_from_yaml("config.yaml")
trainer = Trainer.from_setup(setup)
trainer.fit(setup.create_model(), setup.train_loader, setup.val_loader)
"""

SCRIPT_P = """from torch.optim import Adam as Opt
from pathlib import Path

Path("must-not-exist").touch()
model = build_teacher() if use_teacher else build_student()
opt = Opt(model.parameters(), lr=0.001)
"""


def prepare(tmp_path: Path, name: str, source: str) -> tuple[Path, Path]:
    config = tmp_path / "config.yaml"
    config.write_text("trainer:\n  max_epochs: 1\n", encoding="utf-8")
    script = tmp_path / name
    script.write_text(source, encoding="utf-8")
    return script, config


def test_standard_xdl_script_maps_trainer_and_config(tmp_path: Path) -> None:
    script, config = prepare(tmp_path, "train.py", SCRIPT_X)
    result = analyze_script(str(script))
    assert result.ok and result.can_run
    trainer = next(
        component for component in result.components if component.kind == "trainer"
    )
    assert (trainer.line_start, trainer.line_end) == (4, 6)
    assert trainer.config_source == str(config.resolve())
    assert result.config_ir and result.config_ir["source_format"] == "yaml"
    assert not result.unresolved


def test_dynamic_script_is_never_executed_and_reports_lines(tmp_path: Path) -> None:
    script, _ = prepare(tmp_path, "train.py", SCRIPT_P)
    result = analyze_script(str(script))
    assert result.ok and not result.can_run
    codes = {(item.code, item.line_start) for item in result.unresolved}
    assert ("side_effect", 4) in codes
    assert ("dynamic_branch", 5) in codes
    optimizer = next(
        component for component in result.components if component.kind == "optimizer"
    )
    assert optimizer.target == "torch.optim:Adam"
    assert optimizer.params["lr"] == 0.001
    assert optimizer.line_start == 6
    assert not (tmp_path / "must-not-exist").exists()


def test_syntax_error_and_non_training_script(tmp_path: Path) -> None:
    broken = tmp_path / "broken.py"
    broken.write_text("model = (\n", encoding="utf-8")
    result = analyze_script(str(broken))
    assert not result.ok
    issue = result.issues[0]
    assert (
        issue["code"] == "syntax_error" and issue["line"] == 1 and issue["column"] >= 1
    )

    plain = tmp_path / "plain.py"
    plain.write_text("print(1)\n", encoding="utf-8")
    plain_result = analyze_script(str(plain))
    assert plain_result.ok and not plain_result.can_run
    assert not plain_result.components
    assert any(
        issue["code"] == "no_training_components" for issue in plain_result.issues
    )


def test_missing_config_requires_a_config_entry(tmp_path: Path) -> None:
    script = tmp_path / "train.py"
    script.write_text(SCRIPT_X, encoding="utf-8")
    result = analyze_script(str(script))
    assert not result.can_run
    assert any(item.code == "config_missing" for item in result.unresolved)


def test_bindings_only_accept_registered_matching_components(tmp_path: Path) -> None:
    script, _ = prepare(tmp_path, "train.py", SCRIPT_P)
    valid = analyze_script(
        str(script),
        bindings=[
            {
                "line_start": 5,
                "line_end": 5,
                "target": "registry:simple_mlp",
                "kind": "model",
            }
        ],
    )
    bound = [item for item in valid.unresolved if item.line_start == 5]
    assert bound and all(
        not item.blocking and item.bound_target == "registry:simple_mlp"
        for item in bound
    )
    assert any(component.status == "bound" for component in valid.components)

    unregistered = analyze_script(
        str(script),
        bindings=[
            {
                "line_start": 5,
                "line_end": 5,
                "target": "registry:not_installed",
                "kind": "model",
            }
        ],
    )
    assert any(issue["code"] == "binding_unregistered" for issue in unregistered.issues)
    assert any(
        item.code == "dynamic_branch" and item.blocking
        for item in unregistered.unresolved
    )

    wrong_kind = analyze_script(
        str(script),
        bindings=[
            {
                "line_start": 5,
                "line_end": 5,
                "target": "registry:simple_mlp",
                "kind": "dataset",
            }
        ],
    )
    assert any(issue["code"] == "binding_port_mismatch" for issue in wrong_kind.issues)


def test_optimizer_alias_and_dynamic_lr_are_not_defaulted(tmp_path: Path) -> None:
    source = """from torch.optim import Adam as Opt
opt = Opt(model.parameters(), lr=read_lr())
"""
    script = tmp_path / "train.py"
    script.write_text(source, encoding="utf-8")
    result = analyze_script(str(script))
    optimizer = next(
        component for component in result.components if component.kind == "optimizer"
    )
    assert optimizer.target == "torch.optim:Adam"
    assert "lr" not in optimizer.params
    dynamic = [item for item in result.unresolved if item.code == "dynamic_parameter"]
    assert dynamic and dynamic[0].line_start == 2
    assert "确认" in dynamic[0].reason
