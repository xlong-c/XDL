"""纯评估 setup_from_yaml, sampler/batch_sampler 配置与 resume 配置测试."""

from pathlib import Path
from textwrap import dedent
import warnings

import pytest
from torch.utils.data import RandomSampler

from xdl.config import setup_from_yaml
from xdl.config.builder import build_dataloader
from xdl.config.errors import ConfigValidationError
from xdl.config.resolver import load_config_with_schema
from xdl.config.schema import DataloaderConfig, TrainerConfig
from xdl.trainer import Trainer
from tests.dataloader_helpers import BucketBatchSampler, RecordingSampler


def _write_yaml(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(dedent(body), encoding="utf-8")
    return path


def test_dataloader_config_schema_has_sampler_fields() -> None:
    assert DataloaderConfig().sampler is None
    assert DataloaderConfig().batch_sampler is None
    assert TrainerConfig().resume_from_checkpoint is None


def test_build_dataloader_supports_sampler_target(tmp_path: Path) -> None:
    from torch.utils.data import Dataset

    class ToyDataset(Dataset):
        def __len__(self) -> int:
            return 10

        def __getitem__(self, idx: int):
            return idx

    loader = build_dataloader(
        ToyDataset(),
        {
            "sampler": {
                "target": "torch.utils.data:RandomSampler",
                "params": {"replacement": True, "num_samples": 6},
            },
            "params": {"batch_size": 3},
        },
    )
    assert isinstance(loader.sampler, RandomSampler)
    assert sum(len(batch) for batch in loader) == 6


def test_build_dataloader_supports_custom_sampler_and_batch_sampler() -> None:
    from torch.utils.data import Dataset

    class ToyDataset(Dataset):
        def __len__(self) -> int:
            return 8

        def __getitem__(self, idx: int):
            return idx

    ds = ToyDataset()
    sampler_loader = build_dataloader(
        ds,
        {
            "sampler": {
                "target": "tests.dataloader_helpers:RecordingSampler",
                "params": {"stride": 2},
            },
            "params": {"batch_size": 2},
        },
    )
    assert isinstance(sampler_loader.sampler, RecordingSampler)
    assert sampler_loader.sampler.dataset is ds
    assert sampler_loader.batch_size == 2

    batch_loader = build_dataloader(
        ds,
        {
            "batch_sampler": {
                "target": "tests.dataloader_helpers:BucketBatchSampler",
                "params": {"batch_size": 4},
            },
        },
    )
    assert isinstance(batch_loader.batch_sampler, BucketBatchSampler)
    assert batch_loader.batch_size is None
    batches = list(batch_loader)
    assert all(len(batch) == 4 for batch in batches)

    with pytest.raises(ConfigValidationError, match="cannot both"):
        build_dataloader(
            ds,
            {
                "sampler": {"target": "torch.utils.data:RandomSampler"},
                "batch_sampler": {
                    "target": "tests.dataloader_helpers:BucketBatchSampler"
                },
            },
        )


def test_setup_from_yaml_sampler_overrides_and_require_train_false(
    tmp_path: Path,
) -> None:
    config_path = _write_yaml(
        tmp_path,
        """
        config_version: 1
        trainer:
          max_epochs: 2
          batch_size: 2
        model:
          target: torch.nn:Linear
          params:
            in_features: 4
            out_features: 2
        train_dataset:
          target: tests.dataloader_helpers:NeverBuiltTrainDataset
          params: {}
        val_dataset:
          target: registry:SyntheticClassificationDataset
          params:
            num_samples: 16
            input_shape: [4]
            num_classes: 2
            seed: 0
        val_dataloader:
          dataset: ${val_dataset}
          params:
            batch_size: 4
          batch_sampler:
            target: tests.dataloader_helpers:BucketBatchSampler
            params:
              batch_size: 6
        logging:
          enable_console: false
          enable_tensorboard: false
        """,
    )
    # 覆盖 batch_sampler 的 batch_size, 同时切换 val_dataset 参数规模
    setup = setup_from_yaml(
        config_path,
        require_train=False,
        overrides={
            "val_dataset": {"params": {"num_samples": 24}},
            "val_dataloader": {"batch_sampler": {"params": {"batch_size": 8}}},
        },
    )
    assert setup.train_loader is None
    assert setup.optimizer is None
    assert setup.loss_fn is None
    assert setup.val_loader is not None
    assert isinstance(setup.val_loader.batch_sampler, BucketBatchSampler)
    assert setup.val_loader.batch_sampler.batch_size == 8
    assert setup.val_loader.batch_sampler.dataset is setup.val_loader.dataset

    with pytest.raises(ConfigValidationError):
        setup_from_yaml(
            config_path,
            require_train=False,
            overrides={"not_a_real_field": 123},
        )


def test_setup_from_yaml_require_train_true_still_requires_train_loader(
    tmp_path: Path,
) -> None:
    config_path = _write_yaml(
        tmp_path,
        """
        model:
          target: torch.nn:Linear
          params: {in_features: 4, out_features: 2}
        optimization:
          optimizer:
            target: torch.optim:SGD
            params: {lr: 0.01}
        loss:
          - target: torch.nn:CrossEntropyLoss
            params: {}
        """,
    )
    with pytest.raises(ConfigValidationError, match="train_dataloader"):
        setup_from_yaml(config_path, require_train=True)


def test_trainer_from_setup_passes_resume_from_checkpoint(tmp_path: Path) -> None:
    resume_dir = tmp_path / "ckpt"
    resume_dir.mkdir()
    config_path = _write_yaml(
        tmp_path,
        f"""
        runtime:
          device: cpu
        trainer:
          max_epochs: 1
          batch_size: 2
          resume_from_checkpoint: "{resume_dir.as_posix()}"
        model:
          target: torch.nn:Linear
          params: {{in_features: 4, out_features: 2}}
        train_dataset:
          target: registry:SyntheticClassificationDataset
          params:
            num_samples: 4
            input_shape: [4]
            num_classes: 2
        train_dataloader:
          dataset: ${{train_dataset}}
        optimization:
          optimizer:
            target: torch.optim:SGD
            params: {{lr: 0.01}}
        loss:
          - target: torch.nn:CrossEntropyLoss
            params: {{}}
        logging:
          enable_console: false
          enable_tensorboard: false
        checkpoint:
          dirpath: "{(tmp_path / "ckpt_out").as_posix()}"
          monitor: null
        """,
    )
    setup = setup_from_yaml(config_path)
    trainer = Trainer.from_setup(setup)
    assert trainer.resume_from_checkpoint is not None
    assert Path(trainer.resume_from_checkpoint) == resume_dir
    assert trainer.checkpoint_callback is not None


def test_setup_from_yaml_no_resolver_deprecation_warning(tmp_path: Path) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        load_config_with_schema(
            {
                "model": {
                    "target": "torch.nn:Linear",
                    "params": {"in_features": 1, "out_features": 1},
                }
            }
        )
    deprecations = [
        w for w in caught if "register_new_resolver() is deprecated" in str(w.message)
    ]
    assert not deprecations


def test_imports_emit_no_optional_dependency_warnings() -> None:
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import xdl.config.setup; import xdl.dataset; import xdl.model",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "跳过注册" not in result.stderr
    assert "register_new_resolver() is deprecated" not in result.stderr
