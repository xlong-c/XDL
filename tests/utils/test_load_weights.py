"""xdl.load_weights 统一权重提取测试."""

from pathlib import Path

import pytest
import torch

import xdl
from xdl.utils.checkpoint import save_checkpoint


def test_load_weights_from_dir_and_file(tmp_path: Path) -> None:
    weight = torch.randn(3, 2)
    sd = {"weight": weight}
    save_checkpoint(tmp_path / "run_last", {"state_dict": {"model": sd}}, format="pt")

    assert xdl.load_weights is not None
    loaded = xdl.load_weights(tmp_path / "run_last")
    assert torch.equal(loaded["weight"], weight)

    direct_pt = tmp_path / "plain.pt"
    torch.save({"state_dict": {"model": sd}}, direct_pt)
    loaded_file = xdl.load_weights(direct_pt, component="model")
    assert torch.equal(loaded_file["weight"], weight)


def test_load_weights_flat_state_dict_and_explicit_component(tmp_path: Path) -> None:
    fc_w = torch.randn(2, 4)
    torch.save(
        {
            "state_dict": {
                "model": {"w": fc_w},
                "ema_model": {"w": torch.ones_like(fc_w)},
            }
        },
        tmp_path / "two.pt",
    )
    ema = xdl.load_weights(tmp_path / "two.pt", component="ema_model")
    assert torch.equal(ema["w"], torch.ones_like(fc_w))

    flat_pt = tmp_path / "flat.pt"
    torch.save({"linear.weight": fc_w}, flat_pt)
    flat = xdl.load_weights(flat_pt)
    assert torch.equal(flat["linear.weight"], fc_w)

    with pytest.raises(KeyError, match="missing"):
        xdl.load_weights(tmp_path / "two.pt", component="missing")

    with pytest.raises(FileNotFoundError):
        xdl.load_weights(tmp_path / "not_exist.pt")
