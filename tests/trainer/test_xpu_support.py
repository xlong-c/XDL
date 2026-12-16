"""XPU device selection and training smoke tests."""

import types

import pytest
import torch

from xdl.trainer import CoreModel, Trainer
from xdl.utils.tools import get_device_rng_state, set_device_rng_state


def _xpu_available() -> bool:
    xpu = getattr(torch, "xpu", None)
    is_available = getattr(xpu, "is_available", None)
    return bool(callable(is_available) and is_available())


XPU_AVAILABLE = _xpu_available()
requires_xpu = pytest.mark.skipif(not XPU_AVAILABLE, reason="Intel XPU not available")


@pytest.mark.parametrize(
    ("cuda_available", "xpu_available", "expected"),
    [
        (True, True, "cuda"),
        (True, False, "cuda"),
        (False, True, "xpu"),
        (False, False, "cpu"),
    ],
)
def test_trainer_auto_device_selection(
    monkeypatch: pytest.MonkeyPatch,
    cuda_available: bool,
    xpu_available: bool,
    expected: str,
) -> None:
    monkeypatch.setattr(
        torch,
        "cuda",
        types.SimpleNamespace(is_available=lambda: cuda_available),
    )
    monkeypatch.setattr(
        torch,
        "xpu",
        types.SimpleNamespace(is_available=lambda: xpu_available),
    )

    for spec in (None, "auto", " AUTO "):
        trainer = Trainer(max_epochs=1, device=spec, callbacks=[])
        assert trainer.device == torch.device(expected)


def test_trainer_explicit_device_is_not_overridden(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        torch,
        "cuda",
        types.SimpleNamespace(is_available=lambda: True),
    )
    monkeypatch.setattr(
        torch,
        "xpu",
        types.SimpleNamespace(is_available=lambda: True),
    )

    assert Trainer(max_epochs=1, device="xpu:1", callbacks=[]).device == torch.device(
        "xpu:1"
    )
    assert Trainer(max_epochs=1, device="cpu", callbacks=[]).device == torch.device(
        "cpu"
    )


class TinyXpuModel(CoreModel):
    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(2, 2)

    def on_train_start(self) -> None:
        pass

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.linear.parameters(), lr=0.1)

    def training_step(self, batch: torch.Tensor, batch_idx: int) -> None:
        del batch_idx
        loss = self.linear(batch).square().mean()
        self.manual_optimization_step(loss, model=self.linear, max_grad_norm=1.0)


@requires_xpu
def test_trainer_auto_selects_local_xpu_without_cuda() -> None:
    if torch.cuda.is_available():
        pytest.skip("CUDA is available and has higher auto-selection priority")

    trainer = Trainer(max_epochs=1, device="auto", callbacks=[])

    assert trainer.device == torch.device("xpu")


@requires_xpu
def test_trainer_trains_tiny_model_on_xpu() -> None:
    torch.manual_seed(0)
    model = TinyXpuModel()
    initial_weight = model.linear.weight.detach().clone()
    trainer = Trainer(
        max_epochs=1,
        device="xpu",
        callbacks=[],
        nan_monitor=False,
    )

    trainer.fit(
        model,
        [torch.randn(4, 2), torch.randn(4, 2)],
    )
    torch.xpu.synchronize()

    assert trainer.device == torch.device("xpu")
    assert all(parameter.device.type == "xpu" for parameter in model.parameters())
    assert not torch.equal(model.linear.weight.detach().cpu(), initial_weight)
    assert model.total_train_steps == 2


@requires_xpu
def test_device_rng_state_round_trip_on_xpu() -> None:
    device = torch.device("xpu")
    state = get_device_rng_state(device)
    first = torch.rand(8, device=device)

    set_device_rng_state(device, state)
    second = torch.rand(8, device=device)

    assert torch.equal(first.cpu(), second.cpu())
