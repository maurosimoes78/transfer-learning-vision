import pytest
import torch
from torch import nn

from tlvision.freezing import FullFineTune, LinearProbe, PartialFineTune, create_freeze_strategy


def _trainable_ids(module):
    return {id(p) for p in module.parameters() if p.requires_grad}


def test_linear_probe_trains_only_the_head(model):
    LinearProbe().apply(model)
    assert _trainable_ids(model.network) == {id(p) for p in model.head.parameters()}
    trainable, total = model.parameter_counts()
    assert trainable == sum(p.numel() for p in model.head.parameters()) < total


def test_partial_trains_head_and_last_stage(model):
    PartialFineTune(num_stages=1).apply(model)
    expected = {id(p) for p in model.head.parameters()} | {id(p) for p in model.stages[-1].parameters()}
    assert _trainable_ids(model.network) == expected
    assert not any(p.requires_grad for p in model.stages[0].parameters())


def test_full_trains_everything(model):
    LinearProbe().apply(model)  # strategies must also unfreeze, not only freeze
    FullFineTune().apply(model)
    trainable, total = model.parameter_counts()
    assert trainable == total


def test_trainable_counts_are_strictly_ordered(model):
    counts = []
    for strategy in (LinearProbe(), PartialFineTune(), FullFineTune()):
        strategy.apply(model)
        counts.append(model.parameter_counts()[0])
    assert counts[0] < counts[1] < counts[2]


def test_frozen_weights_do_not_change_after_a_step(model):
    strategy = LinearProbe()
    strategy.apply(model)
    frozen_before = [p.detach().clone() for p in model.stages[0].parameters()]
    head_before = model.head.weight.detach().clone()
    optimizer = torch.optim.SGD(strategy.param_groups(model, 0.1))
    strategy.set_train_mode(model)
    model.network(torch.randn(4, 3, 64, 64)).sum().backward()
    optimizer.step()
    for before, after in zip(frozen_before, model.stages[0].parameters(), strict=True):
        assert torch.equal(before, after)
        assert after.grad is None
    assert not torch.equal(head_before, model.head.weight)


def test_frozen_batchnorm_stays_in_eval_mode(model):
    strategy = LinearProbe()
    strategy.apply(model)
    strategy.set_train_mode(model)
    norms = [m for m in model.network.modules() if isinstance(m, nn.BatchNorm2d)]
    assert norms and all(not m.training for m in norms)
    stats_before = norms[0].running_mean.clone()
    model.network(torch.randn(4, 3, 64, 64))
    assert torch.equal(stats_before, norms[0].running_mean)


def test_full_fine_tuning_keeps_batchnorm_in_train_mode(model):
    strategy = FullFineTune()
    strategy.apply(model)
    strategy.set_train_mode(model)
    assert all(m.training for m in model.network.modules() if isinstance(m, nn.BatchNorm2d))


def test_param_groups_use_reduced_backbone_lr(model):
    strategy = FullFineTune(backbone_lr_scale=0.1)
    strategy.apply(model)
    groups = strategy.param_groups(model, 1e-3)
    assert [g["lr"] for g in groups] == pytest.approx([1e-3, 1e-4])
    grouped = sum(p.numel() for g in groups for p in g["params"])
    assert grouped == model.parameter_counts()[1]


def test_linear_probe_has_a_single_param_group(model):
    strategy = LinearProbe()
    strategy.apply(model)
    assert len(strategy.param_groups(model, 1e-3)) == 1


def test_factory_passes_only_accepted_arguments():
    strategy = create_freeze_strategy("partial", num_stages=2, backbone_lr_scale=0.5)
    assert (strategy.num_stages, strategy.backbone_lr_scale) == (2, 0.5)
    assert isinstance(create_freeze_strategy("linear_probe", num_stages=2), LinearProbe)


def test_partial_rejects_zero_stages():
    with pytest.raises(ValueError):
        PartialFineTune(num_stages=0)
