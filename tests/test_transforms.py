import pytest
import torch
from PIL import Image

from tlvision.transforms import AUGMENTATIONS, IMAGENET_MEAN, IMAGENET_STD, build_transform

MEAN_RGB = tuple(round(255 * m) for m in IMAGENET_MEAN)


@pytest.fixture
def image():
    return Image.new("RGB", (320, 240), color=MEAN_RGB)


def test_eval_transform_shape_and_normalisation(image):
    tensor = build_transform(128)(image)
    assert tensor.shape == (3, 128, 128)
    assert tensor.dtype == torch.float32
    # A flat image at the ImageNet mean colour normalises to (almost) zero.
    assert tensor.abs().max() < 0.5 / 255 / min(IMAGENET_STD) + 1e-6


def test_eval_transform_is_deterministic(image):
    transform = build_transform(96)
    assert torch.equal(transform(image), transform(image))


@pytest.mark.parametrize("name", AUGMENTATIONS.names())
def test_every_augmentation_produces_the_target_size(image, name):
    assert build_transform(112, name)(image).shape == (3, 112, 112)


def test_augmentation_is_reproducible_under_a_seed():
    noisy = Image.fromarray((torch.rand(200, 260, 3) * 255).byte().numpy())
    transform = build_transform(96, "strong")
    torch.manual_seed(7)
    first = transform(noisy)
    torch.manual_seed(7)
    assert torch.equal(first, transform(noisy))
    assert not torch.equal(first, transform(noisy))
