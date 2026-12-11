"""Backbone construction (Factory Method + Registry).

Each builder loads a torchvision ImageNet model, swaps its classification layer for
a freshly initialised one sized to the target dataset, and describes the network
as an ordered list of *stages* plus a *head*. Freezing strategies only ever talk to
that description (:class:`TransferModel`), never to architecture-specific
attributes, so adding a backbone never touches the strategies or the trainer.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from torch import nn
from torchvision import models

from .registry import Registry


@dataclass
class TransferModel:
    """A classifier split into feature-extraction stages and a trainable head."""

    name: str
    network: nn.Module
    stages: list[nn.Module]
    head: nn.Module

    def parameter_counts(self) -> tuple[int, int]:
        """Return ``(trainable, total)`` parameter counts."""
        params = list(self.network.parameters())
        trainable = sum(p.numel() for p in params if p.requires_grad)
        return trainable, sum(p.numel() for p in params)


BackboneBuilder = Callable[[int, bool], TransferModel]
BACKBONES: Registry[BackboneBuilder] = Registry("backbone")


@BACKBONES.register("resnet18")
def _resnet18(num_classes: int, pretrained: bool) -> TransferModel:
    return _build_resnet("resnet18", models.resnet18, models.ResNet18_Weights, num_classes, pretrained)


@BACKBONES.register("resnet50")
def _resnet50(num_classes: int, pretrained: bool) -> TransferModel:
    return _build_resnet("resnet50", models.resnet50, models.ResNet50_Weights, num_classes, pretrained)


@BACKBONES.register("mobilenet_v3_large")
def _mobilenet_v3_large(num_classes: int, pretrained: bool) -> TransferModel:
    weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
    net = models.mobilenet_v3_large(weights=weights)
    # classifier = [Linear(960, 1280), Hardswish, Dropout, Linear(1280, 1000)]
    in_features = net.classifier[-1].in_features
    net.classifier[-1] = nn.Linear(in_features, num_classes)
    pre_head = nn.ModuleList(list(net.classifier)[:-1])
    return TransferModel(
        name="mobilenet_v3_large",
        network=net,
        stages=[*net.features, pre_head],
        head=net.classifier[-1],
    )


def _build_resnet(
    name: str,
    constructor: Callable[..., models.ResNet],
    weights_enum: type[models.WeightsEnum],
    num_classes: int,
    pretrained: bool,
) -> TransferModel:
    net = constructor(weights=weights_enum.DEFAULT if pretrained else None)
    net.fc = nn.Linear(net.fc.in_features, num_classes)
    stem = nn.ModuleList([net.conv1, net.bn1])
    return TransferModel(
        name=name,
        network=net,
        stages=[stem, net.layer1, net.layer2, net.layer3, net.layer4],
        head=net.fc,
    )


def create_backbone(name: str, num_classes: int, pretrained: bool = True) -> TransferModel:
    """Factory entry point used by the CLI and the tests."""
    return BACKBONES.get(name)(num_classes, pretrained)
