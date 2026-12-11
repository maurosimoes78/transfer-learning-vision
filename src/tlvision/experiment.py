"""Composition root: wires dataset, backbone, strategy and trainer for one run."""

from __future__ import annotations

import gc
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from PIL import Image

from .backbones import TransferModel, create_backbone
from .data import DATASETS, DataSplits, make_loader
from .freezing import create_freeze_strategy
from .reproducibility import seed_everything
from .training import ClassificationTrainer, ConsoleObserver, EvalMetrics
from .transforms import build_transform


@dataclass
class RunConfig:
    backbone: str = "resnet18"
    strategy: str = "linear_probe"
    dataset: str = "oxford_pet"
    data_root: str = "data"
    output_dir: str = "runs"
    epochs: int = 8
    batch_size: int = 64
    lr: float = 1e-3
    backbone_lr_scale: float = 0.1
    partial_stages: int = 1
    weight_decay: float = 1e-4
    label_smoothing: float = 0.1
    image_size: int = 224
    augmentation: str = "basic"
    val_fraction: float = 0.1
    num_workers: int = 4
    seed: int = 42
    deterministic: bool = False
    mixed_precision: bool = True
    pretrained: bool = True
    device: str = "auto"

    @property
    def run_name(self) -> str:
        return f"{self.backbone}-{self.strategy}"

    @property
    def run_dir(self) -> Path:
        return Path(self.output_dir) / self.run_name


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def load_splits(config: RunConfig) -> DataSplits:
    source = DATASETS.get(config.dataset)()
    return source.load(Path(config.data_root), config.image_size, config.augmentation, config.seed, config.val_fraction)


def run_experiment(config: RunConfig) -> dict:
    """Train, evaluate on the test split, and persist metrics and the checkpoint."""
    generator = seed_everything(config.seed, config.deterministic)
    device = resolve_device(config.device)
    splits = load_splits(config)
    model = create_backbone(config.backbone, len(splits.class_names), config.pretrained)
    strategy = create_freeze_strategy(
        config.strategy, num_stages=config.partial_stages, backbone_lr_scale=config.backbone_lr_scale
    )
    trainer = ClassificationTrainer(
        model,
        strategy,
        device,
        lr=config.lr,
        weight_decay=config.weight_decay,
        mixed_precision=config.mixed_precision,
        observers=[ConsoleObserver()],
        label_smoothing=config.label_smoothing,
    )
    trainable, total = model.parameter_counts()
    print(f"[{config.run_name}] trainable params {trainable:,} / {total:,} on {device}", flush=True)

    train_loader = make_loader(splits.train, config.batch_size, True, config.num_workers, generator)
    val_loader = make_loader(splits.val, config.batch_size, False, config.num_workers)
    test_loader = make_loader(splits.test, config.batch_size, False, config.num_workers)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    fit = trainer.fit(train_loader, val_loader, config.epochs)
    test = trainer.evaluate(test_loader)
    peak_mb = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0.0

    metrics = {
        "run": config.run_name,
        "config": asdict(config),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "trainable_params": trainable,
        "total_params": total,
        "train_samples": len(splits.train),
        "val_samples": len(splits.val),
        "test": asdict(test),
        "peak_gpu_memory_mb": round(peak_mb, 1),
        **fit.to_dict(),
    }
    config.run_dir.mkdir(parents=True, exist_ok=True)
    (config.run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    save_checkpoint(config.run_dir / "model.pt", model, config, splits.class_names)
    print(f"[{config.run_name}] test top1 {test.top1:.4f} top5 {test.top5:.4f} in {fit.train_time_s:.1f}s", flush=True)

    del trainer, model, train_loader, val_loader, test_loader
    release_gpu_memory()
    return metrics


def evaluate_checkpoint(path: Path, config: RunConfig) -> EvalMetrics:
    """Score a saved checkpoint on the test split of the dataset it was trained on."""
    model, saved, _ = load_checkpoint(path)
    config.backbone, config.image_size = saved.backbone, saved.image_size
    splits = load_splits(config)
    device = resolve_device(config.device)
    trainer = ClassificationTrainer(
        model, create_freeze_strategy("full"), device, mixed_precision=config.mixed_precision
    )
    metrics = trainer.evaluate(make_loader(splits.test, config.batch_size, False, config.num_workers))
    release_gpu_memory()
    return metrics


def save_checkpoint(path: Path, model: TransferModel, config: RunConfig, class_names: list[str]) -> None:
    torch.save(
        {"state_dict": model.network.state_dict(), "config": asdict(config), "class_names": class_names}, path
    )


def load_checkpoint(path: Path) -> tuple[TransferModel, RunConfig, list[str]]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    config = RunConfig(**payload["config"])
    model = create_backbone(config.backbone, len(payload["class_names"]), pretrained=False)
    model.network.load_state_dict(payload["state_dict"])
    model.network.eval()
    return model, config, payload["class_names"]


@torch.no_grad()
def predict(path: Path, images: list[Path], top_k: int = 3, device: str = "auto") -> list[dict]:
    """Return the ``top_k`` classes and probabilities for each image."""
    model, config, class_names = load_checkpoint(path)
    dev = resolve_device(device)
    model.network.to(dev)
    transform = build_transform(config.image_size)
    batch = torch.stack([transform(Image.open(p).convert("RGB")) for p in images]).to(dev)
    probs = model.network(batch).softmax(1).cpu()
    k = min(top_k, probs.size(1))
    values, indices = probs.topk(k, dim=1)
    results = [
        {
            "image": str(p),
            "predictions": [
                {"label": class_names[i], "probability": round(v, 4)}
                for v, i in zip(row_v.tolist(), row_i.tolist(), strict=True)
            ],
        }
        for p, row_v, row_i in zip(images, values, indices, strict=True)
    ]
    del model, batch
    release_gpu_memory()
    return results


def release_gpu_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
