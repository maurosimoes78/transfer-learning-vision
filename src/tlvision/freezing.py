"""Which weights are trained, and at which learning rate (Strategy pattern).

A :class:`FreezeStrategy` decides three things for a :class:`TransferModel`:

* which parameters receive gradients (``apply``);
* the optimiser parameter groups, so that pretrained layers can use a smaller
  learning rate than the new head (``param_groups``);
* keeping BatchNorm layers whose weights are frozen in eval mode, so that their
  running statistics are not silently updated during training (``set_train_mode``).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable

from torch import nn

from .backbones import TransferModel
from .registry import Registry

_NORM_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)


class FreezeStrategy(ABC):
    """Strategy interface: how much of a pretrained network is adapted."""

    name: str

    def __init__(self, backbone_lr_scale: float = 0.1) -> None:
        self.backbone_lr_scale = backbone_lr_scale

    @abstractmethod
    def trainable_stages(self, model: TransferModel) -> list[nn.Module]:
        """Backbone stages that are trained in addition to the head."""

    def apply(self, model: TransferModel) -> None:
        _set_requires_grad(model.network.parameters(), False)
        for stage in self.trainable_stages(model):
            _set_requires_grad(stage.parameters(), True)
        _set_requires_grad(model.head.parameters(), True)

    def param_groups(self, model: TransferModel, base_lr: float) -> list[dict]:
        groups = [{"params": list(model.head.parameters()), "lr": base_lr}]
        backbone = [
            p for stage in self.trainable_stages(model) for p in stage.parameters() if p.requires_grad
        ]
        if backbone:
            groups.append({"params": backbone, "lr": base_lr * self.backbone_lr_scale})
        return groups

    def set_train_mode(self, model: TransferModel) -> None:
        """Put the network in train mode, keeping fully frozen norm layers in eval."""
        model.network.train()
        for module in model.network.modules():
            if isinstance(module, _NORM_TYPES) and not any(
                p.requires_grad for p in module.parameters()
            ):
                module.eval()


FREEZE_STRATEGIES: Registry[type[FreezeStrategy]] = Registry("freeze strategy")


@FREEZE_STRATEGIES.register("linear_probe")
class LinearProbe(FreezeStrategy):
    """Frozen feature extractor; only the new classification layer is trained."""

    name = "linear_probe"

    def trainable_stages(self, model: TransferModel) -> list[nn.Module]:
        return []


@FREEZE_STRATEGIES.register("partial")
class PartialFineTune(FreezeStrategy):
    """Train the head and the last ``num_stages`` backbone stages."""

    name = "partial"

    def __init__(self, num_stages: int = 1, backbone_lr_scale: float = 0.1) -> None:
        super().__init__(backbone_lr_scale)
        if num_stages < 1:
            raise ValueError("num_stages must be >= 1")
        self.num_stages = num_stages

    def trainable_stages(self, model: TransferModel) -> list[nn.Module]:
        return model.stages[-self.num_stages :]


@FREEZE_STRATEGIES.register("full")
class FullFineTune(FreezeStrategy):
    """Every layer is trained; pretrained layers use a reduced learning rate."""

    name = "full"

    def trainable_stages(self, model: TransferModel) -> list[nn.Module]:
        return list(model.stages)


def create_freeze_strategy(name: str, **kwargs) -> FreezeStrategy:
    """Factory for strategies by CLI name; unknown keyword arguments are ignored."""
    cls = FREEZE_STRATEGIES.get(name)
    accepted = cls.__init__.__code__.co_varnames
    return cls(**{k: v for k, v in kwargs.items() if k in accepted})


def _set_requires_grad(params: Iterable[nn.Parameter], flag: bool) -> None:
    for p in params:
        p.requires_grad_(flag)
