"""测试用自定义 sampler / batch_sampler / dataset 组件."""

from typing import Any, Dict, Iterator, List


class RecordingSampler:
    def __init__(self, dataset: Any, stride: int = 1) -> None:
        self.dataset = dataset
        self.stride = stride
        self.epochs: List[int] = []

    def __iter__(self) -> Iterator[int]:
        indices = list(range(len(self.dataset)))
        if self.epochs and self.epochs[-1] % 2 == 1:
            indices.reverse()
        return iter(indices[:: max(1, self.stride)])

    def __len__(self) -> int:
        return len(range(0, len(self.dataset), max(1, self.stride)))

    def set_epoch(self, epoch: int) -> None:
        self.epochs.append(epoch)


class BucketBatchSampler:
    def __init__(self, dataset: Any, batch_size: int = 2) -> None:
        self.dataset = dataset
        self.batch_size = batch_size
        self.epochs: List[int] = []
        self.set_epoch_calls = 0

    def __iter__(self) -> Iterator[List[int]]:
        indices = list(range(len(self.dataset)))
        if self.epochs and self.epochs[-1] % 2 == 1:
            indices.reverse()
        for start in range(0, len(indices), self.batch_size):
            yield indices[start : start + self.batch_size]

    def __len__(self) -> int:
        size = len(self.dataset)
        return (size + self.batch_size - 1) // self.batch_size

    def set_epoch(self, epoch: int) -> None:
        self.epochs.append(epoch)
        self.set_epoch_calls += 1


class NeverBuiltTrainDataset:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise AssertionError("train dataset must not be built in eval-only mode")
