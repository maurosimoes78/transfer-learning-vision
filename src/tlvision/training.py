"""Training loop (Template Method) with pluggable epoch observers (Observer)."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field

import torch
from torch import nn
from torch.utils.data import DataLoader

from .backbones import TransferModel
from .freezing import FreezeStrategy


@dataclass
class EpochMetrics:
    epoch: int
    train_loss: float
    train_acc: float
    val_loss: float
    val_acc: float
    epoch_time_s: float
    lr: float


@dataclass
class EvalMetrics:
    loss: float
    top1: float
    top5: float
    num_samples: int


@dataclass
class FitResult:
    history: list[EpochMetrics] = field(default_factory=list)
    train_time_s: float = 0.0
    best_val_acc: float = 0.0
    best_epoch: int = 0

    def to_dict(self) -> dict:
        return {**asdict(self), "history": [asdict(m) for m in self.history]}


class EpochObserver(ABC):
    """Observer interface notified after every epoch."""

    @abstractmethod
    def on_epoch_end(self, metrics: EpochMetrics) -> None: ...


class ConsoleObserver(EpochObserver):
    def on_epoch_end(self, metrics: EpochMetrics) -> None:
        print(
            f"epoch {metrics.epoch:>2}  train_loss {metrics.train_loss:.4f}  train_acc {metrics.train_acc:.4f}  "
            f"val_loss {metrics.val_loss:.4f}  val_acc {metrics.val_acc:.4f}  ({metrics.epoch_time_s:.1f}s)",
            flush=True,
        )


class Trainer(ABC):
    """Template Method: :meth:`fit` fixes the epoch skeleton, subclasses fill the steps.

    The skeleton is: configure the optimiser -> for each epoch { train one epoch ->
    validate -> step the scheduler -> notify observers -> keep the best weights } ->
    restore the best weights. Subclasses provide :meth:`compute_loss` (and may
    override :meth:`configure_optimizer`).
    """

    def __init__(
        self,
        model: TransferModel,
        strategy: FreezeStrategy,
        device: torch.device,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        mixed_precision: bool = True,
        observers: list[EpochObserver] | None = None,
    ) -> None:
        self.model = model
        self.strategy = strategy
        self.device = device
        self.lr = lr
        self.weight_decay = weight_decay
        self.use_amp = mixed_precision and device.type == "cuda"
        self.observers = observers or []
        self.scaler = torch.amp.GradScaler(device.type, enabled=self.use_amp)
        strategy.apply(model)
        model.network.to(device)

    # ----- template method -------------------------------------------------
    def fit(self, train_loader: DataLoader, val_loader: DataLoader, epochs: int) -> FitResult:
        optimizer, scheduler = self.configure_optimizer(epochs * len(train_loader))
        result = FitResult()
        best_state = None
        start = time.perf_counter()
        for epoch in range(1, epochs + 1):
            epoch_start = time.perf_counter()
            train_loss, train_acc = self.train_epoch(train_loader, optimizer, scheduler)
            val = self.evaluate(val_loader)
            self._synchronize()
            metrics = EpochMetrics(
                epoch=epoch,
                train_loss=train_loss,
                train_acc=train_acc,
                val_loss=val.loss,
                val_acc=val.top1,
                epoch_time_s=time.perf_counter() - epoch_start,
                lr=optimizer.param_groups[0]["lr"],
            )
            result.history.append(metrics)
            for observer in self.observers:
                observer.on_epoch_end(metrics)
            if val.top1 > result.best_val_acc:
                result.best_val_acc, result.best_epoch = val.top1, epoch
                best_state = {k: v.detach().clone() for k, v in self.model.network.state_dict().items()}
        result.train_time_s = time.perf_counter() - start
        if best_state is not None:
            self.model.network.load_state_dict(best_state)
        return result

    # ----- steps ---------------------------------------------------------------
    def configure_optimizer(self, total_steps: int):
        groups = self.strategy.param_groups(self.model, self.lr)
        optimizer = torch.optim.AdamW(groups, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=[g["lr"] for g in groups], total_steps=max(total_steps, 1), pct_start=0.1
        )
        return optimizer, scheduler

    def train_epoch(self, loader: DataLoader, optimizer, scheduler) -> tuple[float, float]:
        self.strategy.set_train_mode(self.model)
        total_loss, correct, seen = 0.0, 0, 0
        for images, targets in loader:
            images, targets = self._to_device(images, targets)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(self.device.type, enabled=self.use_amp):
                logits = self.model.network(images)
                loss = self.compute_loss(logits, targets)
            self.scaler.scale(loss).backward()
            self.scaler.step(optimizer)
            self.scaler.update()
            scheduler.step()
            total_loss += loss.item() * targets.size(0)
            correct += (logits.argmax(1) == targets).sum().item()
            seen += targets.size(0)
        return total_loss / max(seen, 1), correct / max(seen, 1)

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> EvalMetrics:
        self.model.network.eval()
        total_loss, top1, top5, seen = 0.0, 0, 0, 0
        for images, targets in loader:
            images, targets = self._to_device(images, targets)
            with torch.autocast(self.device.type, enabled=self.use_amp):
                logits = self.model.network(images).float()
                loss = self.compute_loss(logits, targets)
            k = min(5, logits.size(1))
            topk = logits.topk(k, dim=1).indices
            top1 += (topk[:, 0] == targets).sum().item()
            top5 += (topk == targets[:, None]).any(1).sum().item()
            total_loss += loss.item() * targets.size(0)
            seen += targets.size(0)
        n = max(seen, 1)
        return EvalMetrics(loss=total_loss / n, top1=top1 / n, top5=top5 / n, num_samples=seen)

    @abstractmethod
    def compute_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor: ...

    # ----- helpers -------------------------------------------------------------
    def _to_device(self, images: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return images.to(self.device, non_blocking=True), targets.to(self.device, non_blocking=True)

    def _synchronize(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)


class ClassificationTrainer(Trainer):
    """Cross-entropy with optional label smoothing."""

    def __init__(self, *args, label_smoothing: float = 0.1, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def compute_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.criterion(logits.float(), targets)
