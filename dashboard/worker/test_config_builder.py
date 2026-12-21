"""Template config builder validation tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from dashboard.worker.config_builder import (
    build_template_config,
    validate_template_defaults,
)
from xdl.config.errors import ConfigValidationError


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_template_builder_applies_allowlisted_override_and_schema(
    tmp_path: Path,
) -> None:
    output = tmp_path / "generated.yaml"
    built = build_template_config(
        REPO_ROOT / "config/unified_logger_example.yaml",
        {"trainer.max_epochs": 3},
        output,
        allowed_paths=("trainer.max_epochs",),
    )

    assert built == output
    config = OmegaConf.load(output)
    assert config.trainer.max_epochs == 3
    assert config.model.target == "registry:simple_mlp"


def test_template_builder_supports_accelerate_schema(tmp_path: Path) -> None:
    output = tmp_path / "accelerate.yaml"
    build_template_config(
        REPO_ROOT / "config/unified_logger_example.yaml",
        {"trainer.max_epochs": 1},
        output,
        allowed_paths=("trainer.max_epochs",),
        use_accelerate=True,
    )
    config = OmegaConf.load(output)
    assert config.accelerate.cpu is False


def test_template_builder_rejects_unlisted_or_missing_paths(tmp_path: Path) -> None:
    source = REPO_ROOT / "config/unified_logger_example.yaml"
    output = tmp_path / "generated.yaml"

    with pytest.raises(ValueError, match="not allowed"):
        build_template_config(
            source,
            {"trainer.max_epochs": 3},
            output,
            allowed_paths=(),
        )

    with pytest.raises(ValueError, match="does not define"):
        build_template_config(
            source,
            {"trainer.not_a_field": 3},
            output,
            allowed_paths=("trainer.not_a_field",),
        )


def test_template_builder_tolerates_interpolations_during_override_check(
    tmp_path: Path,
) -> None:
    """override 校验不得提前解析插值 (xdl context 尚未注入)."""
    source = tmp_path / "template.yaml"
    source.write_text(
        "config_version: 1\n"
        "runtime:\n"
        "  output_dir: ${xdl.abspath:${xdl.config_dir},../out}\n"
        "trainer:\n"
        "  max_epochs: 1\n"
        "task:\n"
        '  target: "xdl.trainer.example_tasks:TinySegmentationTask"\n'
        "train_dataset:\n"
        '  target: "registry:SyntheticClassificationDataset"\n'
        "  params:\n"
        "    num_samples: 4\n"
        "train_dataloader:\n"
        "  dataset: ${train_dataset}\n",
        encoding="utf-8",
    )
    output = tmp_path / "generated.yaml"
    built = build_template_config(
        source,
        {"trainer.max_epochs": 2},
        output,
        allowed_paths=("trainer.max_epochs",),
        system_overrides={"runtime.output_dir": str(tmp_path / "run")},
    )
    config = OmegaConf.load(built)
    assert config.trainer.max_epochs == 2
    assert config.runtime.output_dir == str(tmp_path / "run")


def test_validate_template_defaults_checks_schema_in_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    source = (REPO_ROOT / "config/unified_logger_example.yaml").read_text(
        encoding="utf-8"
    )
    allowed_paths = ("trainer.max_epochs", "trainer")
    validate_template_defaults(
        source, {"trainer.max_epochs": 3}, allowed_paths=allowed_paths
    )
    with pytest.raises(ConfigValidationError, match="max_epochs"):
        validate_template_defaults(
            source, {"trainer.max_epochs": "wrong"}, allowed_paths=allowed_paths
        )
    with pytest.raises(ValueError, match="not allowed"):
        validate_template_defaults(
            source, {"task.target": "other"}, allowed_paths=allowed_paths
        )
    with pytest.raises(ValueError, match="as a scalar"):
        validate_template_defaults(
            source, {"trainer": "wrong"}, allowed_paths=allowed_paths
        )
    indirect = source.replace(
        'target: "registry:', 'target: "${runtime.experiment_name} # registry:', 1
    )
    assert indirect != source
    with pytest.raises(ValueError, match="targets must be literal"):
        validate_template_defaults(indirect, {}, allowed_paths=allowed_paths)
    assert not list(tmp_path.iterdir())


def test_validate_registered_template_defaults() -> None:
    catalog = json.loads(
        (REPO_ROOT / "dashboard/templates/catalog.json").read_text(encoding="utf-8")
    )
    for item in catalog["templates"]:
        definition = OmegaConf.load(REPO_ROOT / "dashboard" / item["definition"])
        defaults = {
            field.path: field.default
            for field in definition.fields
            if field.get("default") is not None
        }
        source = (REPO_ROOT / item["source_config"]).read_text(encoding="utf-8")
        validate_template_defaults(
            source, defaults, allowed_paths=tuple(item["allowed_overrides"])
        )
