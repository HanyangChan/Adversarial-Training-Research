import copy
from pathlib import Path

import pytest
import torch
import yaml

from proposed.config import validate
from proposed.core import train_step
from proposed.train import init_delta
from tdat.model import build_model


ROOT = Path(__file__).resolve().parents[1]


def load_config(name):
    return validate(yaml.safe_load((ROOT / name).read_text(encoding='utf-8')))


def test_uniform_start_changes_distribution_with_same_draws():
    baseline = load_config('configs/cifar10_baseline.yaml')
    uniform = load_config('proposed/cifar10_tdat_b.yaml')
    x = torch.empty(2, 3, 32, 32)
    epsilon = 8 / 255

    torch.manual_seed(0)
    original = init_delta(x, epsilon, epsilon, baseline)
    original_rng = torch.get_rng_state()
    torch.manual_seed(0)
    delta = init_delta(x, epsilon, epsilon, uniform)

    assert delta.abs().max() < epsilon
    torch.testing.assert_close(delta.sign() * epsilon, original)
    assert torch.equal(torch.get_rng_state(), original_rng)


def test_pgd2_continues_from_first_update_and_keeps_batchnorm_update_count():
    torch.manual_seed(0)
    baseline = load_config('configs/cifar10_baseline.yaml')
    pgd2 = load_config('proposed/cifar10_tdat_c_pgd2.yaml')
    model = build_model().train()
    pgd2_model = copy.deepcopy(model)
    x = torch.rand(2, 3, 32, 32)
    y = torch.tensor([0, 1])
    epsilon = 8 / 255
    delta = init_delta(x, epsilon, epsilon, baseline)

    baseline_delta, _ = train_step(model, torch.optim.SGD(model.parameters(), lr=0.1),
                                   x, y, delta.clone(), 0, baseline)
    attack_inputs = []
    hook = pgd2_model.register_forward_pre_hook(
        lambda _, args: attack_inputs.append(args[0].detach())
    )
    pgd2_delta, losses = train_step(pgd2_model, torch.optim.SGD(pgd2_model.parameters(), lr=0.1),
                                    x, y, delta.clone(), 0, pgd2)
    hook.remove()

    assert len(attack_inputs) == 3
    torch.testing.assert_close(attack_inputs[0], x + delta)
    torch.testing.assert_close(attack_inputs[1], x + baseline_delta)
    torch.testing.assert_close(attack_inputs[2], x + pgd2_delta)
    assert not torch.equal(pgd2_delta, baseline_delta)
    assert pgd2_delta.abs().max() <= epsilon
    assert 0 <= (x + pgd2_delta).min() <= (x + pgd2_delta).max() <= 1
    assert torch.isfinite(torch.tensor(losses['loss']))
    assert pgd2_model.bn1.num_batches_tracked == model.bn1.num_batches_tracked == 2
    assert pgd2_model.bn1.track_running_stats


def test_pgd5_runs_five_steps_and_keeps_batchnorm_update_count():
    torch.manual_seed(0)
    baseline = load_config('configs/cifar10_baseline.yaml')
    pgd5 = load_config('proposed/cifar10_tdat_c_pgd5.yaml')
    model = build_model().train()
    pgd5_model = copy.deepcopy(model)
    x = torch.rand(2, 3, 32, 32)
    y = torch.tensor([0, 1])
    epsilon = 8 / 255
    delta = init_delta(x, epsilon, epsilon, baseline)

    train_step(model, torch.optim.SGD(model.parameters(), lr=0.1),
               x, y, delta.clone(), 0, baseline)
    attack_inputs = []
    hook = pgd5_model.register_forward_pre_hook(
        lambda _, args: attack_inputs.append(args[0].detach())
    )
    pgd5_delta, losses = train_step(pgd5_model, torch.optim.SGD(pgd5_model.parameters(), lr=0.1),
                                    x, y, delta.clone(), 0, pgd5)
    hook.remove()

    assert len(attack_inputs) == 6
    torch.testing.assert_close(attack_inputs[0], x + delta)
    torch.testing.assert_close(attack_inputs[-1], x + pgd5_delta)
    assert pgd5_delta.abs().max() <= epsilon + 1e-6
    assert 0 <= (x + pgd5_delta).min() <= (x + pgd5_delta).max() <= 1
    assert torch.isfinite(torch.tensor(losses['loss']))
    assert pgd5_model.bn1.num_batches_tracked == model.bn1.num_batches_tracked == 2
    assert pgd5_model.bn1.track_running_stats


@pytest.mark.parametrize(('key', 'value'), [
    ('perturbation_init', 'kaiming'),
    ('train_attack_steps', 0),
    ('train_attack_steps', True),
])
def test_reject_invalid_training_attack_settings(key, value):
    config = load_config('configs/cifar10_baseline.yaml')
    config[key] = value
    with pytest.raises(ValueError, match=key):
        validate(config)
