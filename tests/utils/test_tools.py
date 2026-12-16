from pathlib import Path
import random
import types

import pytest
import torch
import yaml

from xdl.utils import resolve_dtype, save_yaml, seed_everything
from xdl.utils.tools import (
    get_auto_device,
    get_device_rng_state,
    set_device_rng_state,
)


def test_resolve_dtype_aliases() -> None:
    assert resolve_dtype("fp32", "cpu") is torch.float32
    assert resolve_dtype("float16", "cuda") is torch.float16
    assert resolve_dtype("bf16", "cuda") is torch.bfloat16
    assert resolve_dtype("auto", "cpu") is torch.float32
    assert resolve_dtype("auto", "cuda") is torch.bfloat16
    assert resolve_dtype("auto", "xpu") is torch.bfloat16
    assert resolve_dtype("auto", "xpu:0") is torch.bfloat16


@pytest.mark.parametrize(
    ("cuda_available", "xpu_available", "expected"),
    [
        (True, True, "cuda"),
        (True, False, "cuda"),
        (False, True, "xpu"),
        (False, False, "cpu"),
    ],
)
def test_get_auto_device_prefers_cuda_then_xpu_then_cpu(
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

    assert get_auto_device() == torch.device(expected)


def test_resolve_dtype_rejects_unknown_name() -> None:
    with pytest.raises(ValueError, match="不支持的 dtype"):
        resolve_dtype("int8", "cpu")


def test_seed_everything_seeds_python_and_torch_rng() -> None:
    seed_everything(123)
    first_random = random.random()
    first_tensor = torch.rand(3)

    seed_everything(123)
    assert random.random() == first_random
    assert torch.equal(torch.rand(3), first_tensor)


def test_seed_everything_seeds_xpu_when_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []

    class FakeXpu:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def manual_seed_all(seed: int) -> None:
            calls.append(seed)

    monkeypatch.setattr(torch, "manual_seed", lambda seed: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch, "xpu", FakeXpu())

    seed_everything(456)

    assert calls == [456]


def test_device_rng_state_round_trip_on_cpu() -> None:
    device = torch.device("cpu")
    state = get_device_rng_state(device)
    first = torch.rand(8)

    set_device_rng_state(device, state)
    second = torch.rand(8)

    assert torch.equal(first, second)


def test_device_rng_state_rejects_unsupported_device() -> None:
    with pytest.raises(ValueError, match="不支持的 RNG 设备类型"):
        get_device_rng_state(torch.device("meta"))


def test_save_yaml_converts_paths_and_tuples(tmp_path: Path) -> None:
    output_path = tmp_path / "nested" / "config.yaml"
    save_yaml(
        {
            "path": tmp_path / "data",
            "tuple_value": ("a", tmp_path / "b"),
            "nested": {"items": [tmp_path / "c"]},
        },
        output_path,
    )

    payload = yaml.safe_load(output_path.read_text(encoding="utf-8"))
    assert payload == {
        "path": str(tmp_path / "data"),
        "tuple_value": ["a", str(tmp_path / "b")],
        "nested": {"items": [str(tmp_path / "c")]},
    }
