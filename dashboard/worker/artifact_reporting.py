"""Report completed, run-local XDL preview files to the Dashboard."""

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from .event_sink import EventSink

_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def preview_reporter(root: Path, sink: EventSink) -> Callable[[Any, int, int], None]:
    """Create the reporter used by the worker's main-rank PreviewCallback."""
    root = root.resolve()

    def report(result: Any, global_step: int, epoch: int) -> None:
        path = result.get("path") if isinstance(result, Mapping) else result
        sample_id = result.get("sample_id") if isinstance(result, Mapping) else None
        if not isinstance(path, (str, Path)):
            raise ValueError("preview result must contain a completed image path")
        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = root / candidate
        if candidate.suffix.lower() not in _IMAGE_EXTENSIONS or candidate.is_symlink():
            raise ValueError("preview result must be a PNG, JPEG or WebP file")
        candidate = candidate.resolve(strict=True)
        relative = candidate.relative_to(root)
        if not candidate.is_file() or candidate.stat().st_size == 0:
            raise ValueError("preview result must be a non-empty regular file")
        payload: dict[str, Any] = {
            "path": relative.as_posix(),
            "global_step": global_step,
            "epoch": epoch,
        }
        if sample_id is not None:
            if not isinstance(sample_id, str) or not 0 < len(sample_id) <= 256:
                raise ValueError("preview sample_id must be a non-empty short string")
            payload["sample_id"] = sample_id
        sink.emit("artifact_ready", payload, reliable=True)

    return report
