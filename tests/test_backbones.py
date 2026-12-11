import pytest
import torch

from tlvision.backbones import BACKBONES, create_backbone


def test_output_shape(model):
    model.network.eval()
    logits = model.network(torch.randn(2, 3, 96, 96))
    assert logits.shape == (2, 5)


def test_head_is_replaced_and_sized_to_dataset(model):
    assert model.head.out_features == 5
    assert model.head.weight.shape[0] == 5


def test_stages_and_head_cover_every_parameter(model):
    covered = {id(p) for stage in model.stages for p in stage.parameters()}
    covered |= {id(p) for p in model.head.parameters()}
    assert covered == {id(p) for p in model.network.parameters()}


@pytest.mark.parametrize("name", BACKBONES.names())
def test_every_registered_backbone_builds(name):
    built = create_backbone(name, num_classes=3, pretrained=False)
    _, total = built.parameter_counts()
    assert total > 0


def test_unknown_backbone_lists_known_names():
    with pytest.raises(KeyError, match="resnet18"):
        create_backbone("vgg_nope", num_classes=3)
