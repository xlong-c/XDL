"""Small, gated CPU task used by the Dashboard browser acceptance test."""

from pathlib import Path
from time import monotonic, sleep
from typing import Any

import torch
from PIL import Image

from xdl.trainer import CoreModel


class VisualizationTask(CoreModel):
    def __init__(self, gate_dir: str) -> None:
        super().__init__()
        self.layer = torch.nn.Linear(1, 1)
        self.gate_dir = Path(gate_dir)
        self.validation_round = 0
        self.preview_round = 0

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.layer.parameters(), lr=0.01)

    def training_step(self, batch: Any, batch_idx: int) -> None:
        for name, value in (
            ("loss", 1.2),
            ("lr", 0.01),
            ("score", 0.3),
            ("aux", 0.5),
            ("items", 1.0),
        ):
            self.log(name, value, prefix="train")

    def validation_step(self, batch: Any, batch_idx: int) -> None:
        self.validation_round += 1
        self._wait(f"validation-{self.validation_round}")
        self.log("loss", (8 - self.validation_round) / 10, prefix="val")
        self.log("accuracy", self.validation_round / 10, prefix="val")

    def save_preview(self, batch: Any, output_dir: Path) -> dict[str, Any]:
        self.preview_round += 1
        image = output_dir / f"preview-{self.preview_round}.png"
        temporary = image.with_suffix(".png.tmp")
        Image.new("RGB", (64, 48), (40 * self.preview_round, 100, 110)).save(
            temporary, format="PNG"
        )
        self._wait(f"preview-{self.preview_round}")
        temporary.replace(image)
        return {"path": image, "sample_id": "fixed-sample"}

    def _wait(self, name: str) -> None:
        (self.gate_dir / f"{name}.waiting").touch()
        deadline = monotonic() + 90
        while not (self.gate_dir / name).exists():
            if monotonic() >= deadline:
                raise TimeoutError(f"browser did not release fixture gate {name}")
            sleep(0.01)


class FailingVisualizationTask(VisualizationTask):
    def training_step(self, batch: Any, batch_idx: int) -> None:
        raise ValueError("intentional CPU fixture failure")
