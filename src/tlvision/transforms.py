"""Image preprocessing and augmentation pipelines."""

from __future__ import annotations

from collections.abc import Callable

from torchvision import transforms as T

from .registry import Registry

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

AugmentationBuilder = Callable[[int], list]
AUGMENTATIONS: Registry[AugmentationBuilder] = Registry("augmentation")


@AUGMENTATIONS.register("none")
def _no_augmentation(image_size: int) -> list:
    return _eval_resize(image_size)


@AUGMENTATIONS.register("basic")
def _basic_augmentation(image_size: int) -> list:
    return [
        T.RandomResizedCrop(image_size, scale=(0.6, 1.0)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    ]


@AUGMENTATIONS.register("strong")
def _strong_augmentation(image_size: int) -> list:
    return [
        T.RandomResizedCrop(image_size, scale=(0.35, 1.0)),
        T.RandomHorizontalFlip(),
        T.TrivialAugmentWide(),
    ]


def build_transform(image_size: int = 224, augmentation: str | None = None) -> T.Compose:
    """Return the training pipeline for ``augmentation`` or, if ``None``, the eval one."""
    spatial = _eval_resize(image_size) if augmentation is None else AUGMENTATIONS.get(augmentation)(image_size)
    return T.Compose([*spatial, T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def _eval_resize(image_size: int) -> list:
    # Standard ImageNet protocol: resize the short side to size/0.875, then centre crop.
    return [T.Resize(round(image_size / 0.875)), T.CenterCrop(image_size)]
