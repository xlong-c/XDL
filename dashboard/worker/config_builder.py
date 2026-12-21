"""Template configuration building backed by OmegaConf and XDL validation."""

from __future__ import annotations

from io import StringIO
from pathlib import Path
from typing import Any, Mapping, Sequence

from omegaconf import DictConfig, OmegaConf

from xdl.config import load_config_with_schema


def build_template_config(
    template_path: str | Path,
    overrides: Mapping[str, Any],
    output_path: str | Path,
    *,
    allowed_paths: Sequence[str],
    system_overrides: Mapping[str, Any] | None = None,
    use_accelerate: bool = False,
) -> Path:
    """Apply allowlisted dot-path overrides and save a validated YAML config."""
    merged = _merge_template_config(
        OmegaConf.load(str(template_path)),
        overrides,
        allowed_paths=allowed_paths,
        system_overrides=system_overrides,
        use_accelerate=use_accelerate,
    )
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config=merged, f=str(destination))
    load_config_with_schema(destination, resolve=True)
    return destination


def validate_template_defaults(
    source: str, overrides: Mapping[str, Any], *, allowed_paths: Sequence[str]
) -> None:
    """Check merged template defaults in memory without creating a run or file."""
    template = OmegaConf.load(StringIO(source))
    merged = _merge_template_config(template, overrides, allowed_paths=allowed_paths)
    _check_static_component_targets(OmegaConf.to_container(template, resolve=False))
    load_config_with_schema(merged, resolve=True)


def _merge_template_config(
    template: DictConfig,
    overrides: Mapping[str, Any],
    *,
    allowed_paths: Sequence[str],
    system_overrides: Mapping[str, Any] | None = None,
    use_accelerate: bool = False,
) -> DictConfig:
    if not isinstance(template, DictConfig):
        raise ValueError("dashboard template must be a mapping")

    allowed = {str(path) for path in allowed_paths}
    raw = OmegaConf.to_container(template, resolve=False)
    merged = OmegaConf.create(raw)
    for path, value in overrides.items():
        if path not in allowed:
            raise ValueError(f"Override path is not allowed: {path}")
        current = _path_value(raw, path)
        if current is _MISSING or isinstance(current, (dict, list)):
            raise ValueError(
                f"Template does not define override path as a scalar: {path}"
            )
        OmegaConf.update(merged, path, value, merge=False)

    for path, value in (system_overrides or {}).items():
        if _path_value(raw, path) is _MISSING:
            raise ValueError(f"Template does not define system path: {path}")
        OmegaConf.update(merged, path, value, merge=False)
    if use_accelerate and _path_value(raw, "accelerate") is _MISSING:
        OmegaConf.update(merged, "accelerate", {"cpu": False}, merge=False)
    return merged


_MISSING = object()


def _path_value(current: Any, path: str) -> Any:
    """Find a path without resolving interpolations or mistaking false for missing."""
    for part in path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return _MISSING
        current = current[part]
    return current


def _check_static_component_targets(value: Any) -> None:
    """Do not let a scalar default pick a target indirectly through interpolation."""
    if isinstance(value, dict):
        for key, child in value.items():
            if key in {"target", "_target_", "module", "class_path"} and (
                not isinstance(child, str) or "${" in child or child == "???"
            ):
                raise ValueError("Template component targets must be literal strings")
            _check_static_component_targets(child)
    elif isinstance(value, list):
        for child in value:
            _check_static_component_targets(child)


__all__ = ["build_template_config", "validate_template_defaults"]
