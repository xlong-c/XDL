"""End-to-end YAML configuration training on Intel XPU."""

from pathlib import Path
from textwrap import dedent

import pytest
import torch

from xdl.callbacks import ModelCheckpoint
from xdl.config import setup_from_yaml
from xdl.trainer import Trainer


def _xpu_available() -> bool:
    xpu = getattr(torch, "xpu", None)
    is_available = getattr(xpu, "is_available", None)
    return bool(callable(is_available) and is_available())


pytestmark = pytest.mark.skipif(not _xpu_available(), reason="Intel XPU not available")


@pytest.mark.parametrize("device_value", ["auto", "xpu"])
def test_yaml_config_trains_and_checkpoints_on_xpu(
    tmp_path: Path,
    device_value: str,
) -> None:
    if device_value == "auto" and torch.cuda.is_available():
        pytest.skip("CUDA has higher priority than XPU for device=auto")
    config_path = tmp_path / f"xpu_{device_value}.yaml"
    config_path.write_text(
        dedent(
            """
            config_version: 1
            runtime:
              device: __DEVICE__
              data_dir: __DATA_DIR__
              output_dir: __OUTPUT_DIR__
              experiment_name: xpu_config_smoke
            trainer:
              max_epochs: 2
              batch_size: 4
              gradient_accumulation_steps: 1
              grad_clip_max_norm: 0.5
            model:
              target: registry:simple_mlp
              params:
                input_size: 192
                hidden_size: 16
                num_classes: 3
            dataloader_defaults:
              batch_size: ${trainer.batch_size}
              num_workers: 0
              pin_memory: false
            train_transforms:
              target: torchvision.transforms:ToTensor
              params: {}
            val_transforms:
              target: torchvision.transforms:ToTensor
              params: {}
            train_dataset:
              target: torchvision.datasets:FakeData
              params:
                size: 8
                image_size: [3, 8, 8]
                num_classes: 3
                random_offset: 10
                transform: ${train_transforms}
            val_dataset:
              target: torchvision.datasets:FakeData
              params:
                size: 4
                image_size: [3, 8, 8]
                num_classes: 3
                random_offset: 100
                transform: ${val_transforms}
            train_dataloader:
              dataset: ${train_dataset}
              params:
                shuffle: false
                drop_last: true
            val_dataloader:
              dataset: ${val_dataset}
              params:
                shuffle: false
                drop_last: false
            optimization:
              optimizer:
                target: torch.optim:SGD
                params:
                  lr: 0.1
                  momentum: 0.9
              scheduler:
                target: torch.optim.lr_scheduler:MultiStepLR
                params:
                  milestones: [1]
                  gamma: 0.5
            loss:
              - target: torch.nn:CrossEntropyLoss
                params: {}
            metrics:
              - target: registry:Accuracy
                params:
                  num_classes: 3
            logging:
              log_dir: __LOG_DIR__
              enable_console: false
              enable_tensorboard: false
            checkpoint:
              dirpath: __CKPT_DIR__
              save_last: true
              save_top_k: 1
              monitor: val_Accuracy
              mode: max
              every_n_epochs: 1
            """
        )
        .replace("__DEVICE__", device_value)
        .replace("__DATA_DIR__", (tmp_path / "data").as_posix())
        .replace("__OUTPUT_DIR__", (tmp_path / "outputs").as_posix())
        .replace("__LOG_DIR__", (tmp_path / "logs").as_posix())
        .replace("__CKPT_DIR__", (tmp_path / "checkpoints").as_posix()),
        encoding="utf-8",
    )

    setup = setup_from_yaml(config_path, device=None)
    trainer = Trainer.from_setup(setup)
    model = setup.create_model()

    assert setup.runtime.device == device_value
    assert trainer.device == torch.device("xpu")

    trainer.fit(model, setup.train_loader, setup.val_loader)
    torch.xpu.synchronize()

    assert all(parameter.device.type == "xpu" for parameter in model.parameters())
    assert model.total_train_steps == 4
    assert trainer.global_step == 4
    assert setup.scheduler.last_epoch == 2
    assert setup.optimizer.param_groups[0]["lr"] == pytest.approx(0.05)
    assert {"val_loss", "val_Accuracy"} <= set(model._step_metrics.values)
    assert {"val_loss", "val_Accuracy"} <= set(model.last_epoch_avg)
    assert torch.isfinite(torch.tensor(model.last_epoch_avg["val_loss"]))
    assert torch.xpu.memory_allocated() > 0

    checkpoints = [
        callback
        for callback in trainer.callbacks
        if isinstance(callback, ModelCheckpoint)
    ]
    assert len(checkpoints) == 1
    assert checkpoints[0].best_k_models
    assert checkpoints[0].last_model_path is not None
    assert Path(checkpoints[0].last_model_path).exists()
