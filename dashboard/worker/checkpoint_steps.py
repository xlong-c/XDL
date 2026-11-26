"""Read saved training steps from legacy dashboard checkpoints."""

import json
import sys
from pathlib import Path
from pickle import UnpicklingError

import torch


def saved_step(directory: Path) -> int | None:
    for name in ("checkpoint.pt", "meta.pt"):
        checkpoint = directory / name
        if checkpoint.is_file():
            # Dashboard checkpoints use the zip format. mmap avoids reading tensor data.
            state = torch.load(
                checkpoint, weights_only=True, mmap=True, map_location="cpu"
            )
            step = state.get("step")
            return step if type(step) is int and step >= 0 else None
    return None


def main() -> None:
    steps: dict[str, int] = {}
    for key, directory in json.load(sys.stdin).items():
        try:
            step = saved_step(Path(directory))
        except (
            AttributeError,
            OSError,
            RuntimeError,
            ValueError,
            TypeError,
            UnpicklingError,
        ) as exc:
            print(f"Cannot read training step for {key}: {exc}", file=sys.stderr)
            continue
        if step is not None:
            steps[key] = step
    json.dump(steps, sys.stdout)


if __name__ == "__main__":
    main()
