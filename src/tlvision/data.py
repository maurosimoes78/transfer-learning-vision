"""Datasets and data loaders.

Datasets are produced by :class:`DatasetSource` implementations (Strategy), so the
trainer and the CLI work the same on Oxford-IIIT Pet and on the synthetic data used
by the tests and the smoke run.
"""

from __future__ import annotations

import csv
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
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


class ImageFileDataset(Dataset):
    """``(path, label)`` pairs read from disk; cheap to pickle into loader workers."""

    def __init__(self, samples: list[tuple[Path, int]], transform=None) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        with Image.open(path) as img:
            image = img.convert("RGB")
        return (self.transform(image) if self.transform else image), label

    @property
    def labels(self) -> list[int]:
        return [label for _, label in self.samples]


@DATASETS.register("oxford_pet")
class OxfordPetSource(DatasetSource):
    """Oxford-IIIT Pet, 37 cat and dog breeds (Parkhi et al., 2012).

    The official ``trainval`` (3,680 images) and ``test`` (3,669 images) splits are
    fetched once from the Parquet export on the Hugging Face Hub and unpacked to
    JPEG files. ``trainval`` is divided into train/validation with a seeded,
    per-class split; ``test`` is only used for the final score.
    """

    URL = "https://huggingface.co/datasets/timm/oxford-iiit-pet/resolve/main/data/{split}-00000-of-00001.parquet"

    def load(self, root: Path, image_size: int, augmentation: str, seed: int, val_fraction: float) -> DataSplits:
        base = Path(root) / "oxford_pet"
        trainval, class_names = self._prepare(base, "train")
        test, _ = self._prepare(base, "test")
        train_idx, val_idx = stratified_split([label for _, label in trainval], val_fraction, seed)
        return DataSplits(
            train=ImageFileDataset([trainval[i] for i in train_idx], build_transform(image_size, augmentation)),
            val=ImageFileDataset([trainval[i] for i in val_idx], build_transform(image_size)),
            test=ImageFileDataset(test, build_transform(image_size)),
            class_names=class_names,
        )

    def _prepare(self, base: Path, split: str) -> tuple[list[tuple[Path, int]], list[str]]:
        image_dir = base / "images"
        index_file = base / f"{split}.csv"
        if not index_file.exists():
            parquet = base / f"{split}.parquet"
            if not parquet.exists():
                base.mkdir(parents=True, exist_ok=True)
                print(f"downloading Oxford-IIIT Pet ({split}) to {parquet}", flush=True)
                urllib.request.urlretrieve(self.URL.format(split=split), parquet)
            self._unpack(parquet, image_dir, index_file)
        rows = list(csv.reader(index_file.read_text().splitlines()))
        samples = [(image_dir / f"{image_id}.jpg", int(label)) for image_id, label in rows]
        names = {int(label): _breed_name(image_id) for image_id, label in rows}
        return samples, [names[i] for i in sorted(names)]

    @staticmethod
    def _unpack(parquet: Path, image_dir: Path, index_file: Path) -> None:
        import pyarrow.parquet as pq

        image_dir.mkdir(parents=True, exist_ok=True)
        table = pq.read_table(parquet, columns=["image", "label", "image_id"]).to_pylist()
        lines = []
        for row in table:
            (image_dir / f"{row['image_id']}.jpg").write_bytes(row["image"]["bytes"])
            lines.append(f"{row['image_id']},{row['label']}")
        index_file.write_text("\n".join(lines) + "\n")


def _breed_name(image_id: str) -> str:
    """``"american_bulldog_138"`` -> ``"American Bulldog"``."""
    return " ".join(word.capitalize() for word in image_id.rsplit("_", 1)[0].split("_"))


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
        # Only the training loader is iterated every epoch; keeping its workers alive
        # avoids re-spawning them, while eval loaders release theirs after each pass.
        persistent_workers=shuffle and num_workers > 0,
        worker_init_fn=seed_worker,
        generator=generator,
    )
