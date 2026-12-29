"""Trainer.validate, 回调时序, autocast 与 set_epoch 回归测试."""

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, List

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

from xdl.callbacks import Callback, ModelCheckpoint
from xdl.trainer import CoreModel, Trainer


class ValTask(CoreModel):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(4, 2)
        self.stages: List[str] = []
        self.train_amp: List[bool] = []
        self.val_amp: List[bool] = []
        self.test_amp: List[bool] = []
        self.autocast_probe: Any = None

    def setup(self, stage: str) -> None:
        self.stages.append(stage)

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.05)

    def _amp_flag(self) -> bool:
        probe = self.autocast_probe
        if callable(probe):
            return bool(probe())
        return False

    def training_step(self, batch: Any, batch_idx: int) -> None:
        self.train_amp.append(self._amp_flag())
        x = batch[0] if isinstance(batch, (tuple, list)) else batch
        opt = self.optimizers[0]
        if self.is_accumulation_start:
            opt.zero_grad()
        loss = nn.functional.cross_entropy(
            self.fc(x), torch.zeros(x.shape[0], dtype=torch.long)
        )
        self.manual_backward(loss)
        if self.is_accumulation_boundary:
            opt.step()
        self.log("loss", loss.detach(), prefix="train")

    def validation_step(self, batch: Any, batch_idx: int) -> None:
        self.val_amp.append(self._amp_flag())
        x = batch[0] if isinstance(batch, (tuple, list)) else batch
        loss = nn.functional.cross_entropy(
            self.fc(x), torch.zeros(x.shape[0], dtype=torch.long)
        )
        self.log("loss", loss.detach(), prefix="val")

    def test_step(self, batch: Any, batch_idx: int) -> None:
        self.test_amp.append(self._amp_flag())
        x = batch[0] if isinstance(batch, (tuple, list)) else batch
        loss = nn.functional.cross_entropy(
            self.fc(x), torch.zeros(x.shape[0], dtype=torch.long)
        )
        self.log("loss", loss.detach(), prefix="test")


class FakeAutocastAccelerator:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.device = torch.device("cpu")
        self.depth = 0
        self.is_main_process = True

    @contextmanager
    def autocast(self) -> Iterator[None]:
        self.depth += 1
        try:
            yield
        finally:
            self.depth -= 1

    @contextmanager
    def accumulate(self) -> Iterator[None]:
        yield

    def prepare(self, *items: Any) -> Any:
        return items[0] if len(items) == 1 else items

    def clip_grad_norm_(self, *args: Any, **kwargs: Any) -> float:
        return 1.0

    def prepare_optimizer(self, optimizer: Any) -> Any:
        return optimizer

    def prepare_scheduler(self, scheduler: Any) -> Any:
        return scheduler

    def backward(self, loss: torch.Tensor) -> None:
        loss.backward()

    def wait_for_everyone(self) -> None:
        pass

    def end_training(self) -> None:
        pass


def _loader(n: int = 8, batch_size: int = 2) -> DataLoader:
    return DataLoader(TensorDataset(torch.randn(n, 4)), batch_size=batch_size)


def test_validate_public_api_manages_lifecycle(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("xdl.trainer.trainer.Accelerator", FakeAutocastAccelerator)
    events: List[str] = []

    class Recorder(Callback):
        def setup(self, trainer, core_module, stage: str) -> None:
            events.append(f"setup:{stage}")

        def on_validation_start(self, trainer, core_module) -> None:
            events.append("validation_start")

        def on_validation_end(self, trainer, core_module, outputs=None) -> None:
            events.append(
                f"validation_end:{sorted(outputs.keys()) if outputs else outputs}"
            )

        def teardown(self, trainer, core_module, stage: str) -> None:
            events.append(f"teardown:{stage}")

    model = ValTask()
    model.train()
    recorder = Recorder()
    trainer = Trainer(max_epochs=1, device="cpu", callbacks=[recorder])

    # 先保存一个 checkpoint 供 validate(ckpt_path=...) 恢复权重
    ckpt_model = ValTask()
    ckpt_path = ckpt_model.save_checkpoint(
        base_dir=str(tmp_path), custom_values={"epoch": 1}, naming_keys=["epoch"]
    )
    original_w = ckpt_model.fc.weight.detach().clone()

    result = trainer.validate(model, _loader(), ckpt_path=ckpt_path)

    assert model.stages == ["validate"]
    assert torch.equal(model.fc.weight, original_w)
    assert result["avg_metrics"] and "val_loss" in result["avg_metrics"]
    assert "val_loss" in model.last_epoch_avg
    assert model._step_metrics.epoch_values == {}
    assert model.training is True  # 恢复原训练模式
    assert events[0] == "setup:validate"
    assert any(e.startswith("validation_end:") for e in events)
    assert events[-1] == "teardown:validate"


def test_validate_with_inference_only(monkeypatch) -> None:
    model = ValTask()
    called: List[Any] = []
    model.inference = lambda data: called.append(data)  # type: ignore[method-assign]
    trainer = Trainer(max_epochs=1, device="cpu")
    result = trainer.validate(model, None, inference_data=[torch.ones(1, 4)])
    assert result["avg_metrics"] == {}
    assert len(called) == 1


def test_autocast_consistent_across_train_val_test(monkeypatch) -> None:
    monkeypatch.setattr("xdl.trainer.trainer.Accelerator", FakeAutocastAccelerator)
    model = ValTask()

    def probe() -> bool:
        attached = model.trainer
        accel = attached.accelerator if attached is not None else None
        return bool(accel is not None and accel.depth > 0)

    model.autocast_probe = probe
    trainer = Trainer(max_epochs=1, precision="bf16", callbacks=[])
    trainer.fit(model, _loader(4), _loader(4))
    trainer.test(model, _loader(4))

    assert model.train_amp and all(model.train_amp)
    assert model.val_amp and all(model.val_amp)
    assert model.test_amp and all(model.test_amp)


def test_callback_priority_last_checkpoint_and_validation_metrics(
    tmp_path: Path,
) -> None:
    observed: dict[str, Any] = {}

    class SummaryCallback(Callback):
        # 默认 priority=999, 应晚于 ModelCheckpoint(priority=50)
        def on_train_end(self, trainer, core_module) -> None:
            ckpt_cb = trainer.checkpoint_callback
            assert ckpt_cb is not None
            observed["last_model_path_in_train_end"] = ckpt_cb.last_model_path

    class ValMetricCallback(Callback):
        def on_validation_epoch_end(self, trainer, core_module, outputs=None) -> None:
            observed["epoch_end_avg"] = core_module.epoch_avg.get("val_loss")

        def on_validation_end(self, trainer, core_module, outputs=None) -> None:
            observed["end_avg"] = core_module.epoch_avg.get("val_loss")
            observed["end_outputs_avg"] = (outputs or {}).get("val_loss")
            observed["clear_after_callbacks"] = bool(
                core_module._step_metrics.epoch_values
            )

    summary_cb = SummaryCallback()
    val_cb = ValMetricCallback()
    trainer = Trainer(max_epochs=1, device="cpu", callbacks=[summary_cb, val_cb])
    trainer.setup_logger(
        checkpoint_dir=str(tmp_path / "ckpt"),
        enable_tensorboard=False,
        enable_tqdm=False,
        monitor="val_loss",
    )
    model = ValTask()
    trainer.fit(model, _loader(4), _loader(4))

    ckpt_cb = trainer.checkpoint_callback
    assert isinstance(ckpt_cb, ModelCheckpoint)
    assert trainer.checkpoint_callbacks == [ckpt_cb]
    assert ckpt_cb.last_model_path is not None
    assert observed["last_model_path_in_train_end"] == ckpt_cb.last_model_path

    val_loss = model.last_epoch_avg.get("val_loss")
    assert val_loss is not None
    assert observed["epoch_end_avg"] == pytest.approx(val_loss)
    assert observed["end_avg"] == pytest.approx(val_loss)
    assert observed["end_outputs_avg"] == pytest.approx(val_loss)
    assert observed["clear_after_callbacks"] is True
    assert model._step_metrics.epoch_values == {}


def test_set_epoch_called_for_sampler_batch_sampler_and_dataset() -> None:
    epochs_ds: List[int] = []

    class EpochDataset(Dataset):
        def __len__(self) -> int:
            return 8

        def __getitem__(self, idx: int):
            return (torch.randn(4), idx)

        def set_epoch(self, epoch: int) -> None:
            epochs_ds.append(epoch)

    from torch.utils.data import Sampler

    class EpochSampler(Sampler):
        def __init__(self) -> None:
            self.epochs: List[int] = []

        def __iter__(self):
            return iter(range(8))

        def __len__(self) -> int:
            return 8

        def set_epoch(self, epoch: int) -> None:
            self.epochs.append(epoch)

    sampler = EpochSampler()
    train_loader = DataLoader(EpochDataset(), sampler=sampler, batch_size=2)
    val_loader = _loader(4)
    model = ValTask()
    trainer = Trainer(max_epochs=2, device="cpu")
    trainer.fit(model, train_loader, val_loader)

    assert sampler.epochs == [0, 1]
    assert epochs_ds == [0, 1]  # 每个 epoch 只调用一次 dataset.set_epoch


def test_batch_sampler_set_epoch_via_train_loader() -> None:
    from torch.utils.data import Sampler

    class SharedBatchSampler(Sampler):
        def __init__(self, data_source: Any) -> None:
            self.data_source = data_source
            self.calls: List[int] = []

        def __iter__(self):
            return iter([[0, 1], [2, 3]])

        def __len__(self) -> int:
            return 2

        def set_epoch(self, epoch: int) -> None:
            self.calls.append(epoch)

    ds = TensorDataset(torch.randn(4, 4))
    bs = SharedBatchSampler(ds)
    loader = DataLoader(ds, batch_sampler=bs)
    trainer = Trainer(max_epochs=3, device="cpu")
    trainer.fit(ValTask(), loader)
    assert bs.calls == [0, 1, 2]
