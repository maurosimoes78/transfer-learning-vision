"""Datasets and data loaders.

Datasets are produced by :class:`DatasetSource` implementations (Strategy), so the
trainer and the CLI work the same on Oxford-IIIT Pet and on the synthetic data used
by the tests and the smoke run.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets

from .registry import Registry
from .reproducibility import seed_worker
from .transforms import build_transform


@dataclass
class DataSplits:
    train: Dataset
    val: Dataset
    test: Dataset
    class_names: list[str]


class DatasetSource(ABC):
    """Strategy interface: where the images come from."""

    @abstractmethod
    def load(self, root: Path, image_size: int, augmentation: str, seed: int, val_fraction: float) -> DataSplits:
        ...


DATASETS: Registry[type[DatasetSource]] = Registry("dataset")


@DATASETS.register("oxford_pet")
class OxfordPetSource(DatasetSource):
    """Oxford-IIIT Pet, 37 cat and dog breeds (Parkhi et al., 2012).

    The official ``trainval`` split is divided into train/validation with a seeded,
    per-class split; the official ``test`` split is only used for the final score.
    """

    def load(self, root: Path, image_size: int, augmentation: str, seed: int, val_fraction: float) -> DataSplits:
        def make(split: str, transform) -> datasets.OxfordIIITPet:
            return datasets.OxfordIIITPet(root, split=split, transform=transform, download=True)

        train_full = make("trainval", build_transform(image_size, augmentation))
        val_full = make("trainval", build_transform(image_size))
        test = make("test", build_transform(image_size))
        train_idx, val_idx = stratified_split(train_full._labels, val_fraction, seed)
        return DataSplits(Subset(train_full, train_idx), Subset(val_full, val_idx), test, list(train_full.classes))


@DATASETS.register("synthetic")
class SyntheticSource(DatasetSource):
    """Random images from ``torchvision.datasets.FakeData``, for tests and smoke runs."""

    num_classes = 4

    def __init__(self, size: int = 64) -> None:
        self.size = size

    def load(self, root: Path, image_size: int, augmentation: str, seed: int, val_fraction: float) -> DataSplits:
        def make(n: int, offset: int, transform) -> datasets.FakeData:
            return datasets.FakeData(
                size=n,
                image_size=(3, image_size, image_size),
                num_classes=self.num_classes,
                transform=transform,
                random_offset=seed + offset,
            )

        n_val = max(1, int(self.size * val_fraction))
        return DataSplits(
            train=make(self.size, 0, build_transform(image_size, augmentation)),
            val=make(n_val, 10_000, build_transform(image_size)),
            test=make(n_val, 20_000, build_transform(image_size)),
            class_names=[f"class_{i}" for i in range(self.num_classes)],
        )


def stratified_split(labels: list[int], val_fraction: float, seed: int) -> tuple[list[int], list[int]]:
    """Split indices so every class keeps ``val_fraction`` of its samples for validation."""
    generator = torch.Generator().manual_seed(seed)
    labels_t = torch.as_tensor(labels)
    train_idx: list[int] = []
    val_idx: list[int] = []
    for cls in labels_t.unique(sorted=True):
        members = torch.nonzero(labels_t == cls).flatten()
        members = members[torch.randperm(len(members), generator=generator)]
        n_val = max(1, round(len(members) * val_fraction))
        val_idx += members[:n_val].tolist()
        train_idx += members[n_val:].tolist()
    return sorted(train_idx), sorted(val_idx)


def make_loader(
    dataset: Dataset, batch_size: int, shuffle: bool, num_workers: int, generator: torch.Generator | None = None
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        worker_init_fn=seed_worker,
        generator=generator,
    )
