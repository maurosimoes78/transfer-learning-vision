import pytest
import torch

from tlvision.backbones import create_backbone


@pytest.fixture(params=["resnet18", "mobilenet_v3_large"])
def model(request):
    torch.manual_seed(0)
    return create_backbone(request.param, num_classes=5, pretrained=False)
