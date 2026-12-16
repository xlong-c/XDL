"""Configured TrainSetupModel optimizer, scheduler, and checkpoint behavior."""

from pathlib import Path

import pytest
import torch

from xdl.callbacks import ModelCheckpoint
from xdl.config.train_setup_model import TrainSetupModel
from xdl.metric import Accuracy
from xdl.trainer import Trainer


def _build_regression_model(
    *,
    lr: float = 0.1,
) -> tuple[TrainSetupModel, torch.optim.Optimizer, torch.nn.Linear]:
    linear = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        linear.weight.fill_(1.0)
    optimizer = torch.optim.SGD(linear.parameters(), lr=lr)
    wrapped = TrainSetupModel(
        model=linear,
        optimizer=optimizer,
        loss_fn=torch.nn.MSELoss(),
    )
    return wrapped, optimizer, linear


def test_train_setup_model_steps_scheduler_once_per_epoch() -> None:
    wrapped, optimizer, _ = _build_regression_model()
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=[1, 2],
        gamma=0.1,
    )
    wrapped._external_scheduler = scheduler
    trainer = Trainer(
        max_epochs=2,
        device="cpu",
        callbacks=[],
        nan_monitor=False,
    )
    batch = (torch.ones(1, 1), torch.zeros(1, 1))

    trainer.fit(wrapped, [batch, batch])

    assert scheduler.last_epoch == 2
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.001)
    assert wrapped.total_train_steps == 4


def test_train_setup_model_respects_gradient_accumulation() -> None:
    wrapped, optimizer, linear = _build_regression_model()
    trainer = Trainer(
        max_epochs=1,
        device="cpu",
        gradient_accumulation_steps=2,
        callbacks=[],
        nan_monitor=False,
    )
    batch = (torch.ones(1, 1), torch.zeros(1, 1))

    trainer.fit(wrapped, [batch, batch, batch])

    # Two accumulated micro batches produce grad=2, then SGD updates 1 - 0.1 * 2.
    assert linear.weight.item() == pytest.approx(0.8)
    assert wrapped.optimizer_step == 1
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.1)


def test_train_setup_model_applies_trainer_gradient_clipping() -> None:
    wrapped, _, linear = _build_regression_model()
    trainer = Trainer(
        max_epochs=1,
        device="cpu",
        grad_clip_max_norm=0.5,
        callbacks=[],
        nan_monitor=False,
    )

    trainer.fit(
        wrapped,
        [(torch.ones(1, 1), torch.zeros(1, 1))],
    )

    # Unclipped MSE grad is 2.0; Trainer clips it to norm 0.5 before SGD.
    assert linear.weight.item() == pytest.approx(0.95)


def test_train_setup_model_best_checkpoint_uses_val_accuracy(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    wrapped = TrainSetupModel(
        model=model,
        optimizer=optimizer,
        loss_fn=torch.nn.CrossEntropyLoss(),
        metrics=[Accuracy(num_classes=2)],
    )
    checkpoint = ModelCheckpoint(
        dirpath=str(tmp_path / "checkpoints"),
        monitor="val_Accuracy",
        mode="max",
        save_top_k=1,
        save_last=True,
        verbose=False,
    )
    trainer = Trainer(
        max_epochs=1,
        device="cpu",
        callbacks=[checkpoint],
        nan_monitor=False,
    )
    train_batch = (torch.randn(8, 2), torch.tensor([0, 1, 0, 1, 0, 1, 0, 1]))
    val_batch = (torch.randn(4, 2), torch.tensor([0, 1, 0, 1]))

    trainer.fit(wrapped, [train_batch], [val_batch])

    assert "val_Accuracy" in wrapped.last_epoch_avg
    assert checkpoint.best_k_models
    assert checkpoint.last_model_path is not None
    assert Path(checkpoint.last_model_path).exists()
