from pathlib import Path

import pytest
import torch
import yaml

from proposed.attack_schedule import attack_budget
from proposed.config import validate
from proposed.core import train_step
from proposed.train import init_delta, make_step
from tdat.core import initialize_delta
from tdat.model import build_model


ROOT = Path(__file__).resolve().parents[1]


def load_config(path):
    return validate(yaml.safe_load((ROOT / path).read_text(encoding='utf-8')))


@pytest.mark.parametrize(('variant', 'schedule', 'init', 'steps', 'alpha'), [
    ('a', True, 'baseline', 1, 8),
    ('b', False, 'uniform', 1, 8),
    ('b_init2', False, 'uniform', 1, 8),
    ('b_warmup', True, 'uniform', 1, 8),
    ('b_momentum', False, 'uniform', 1, 8),
    ('b_adam', False, 'uniform', 1, 8),
    ('c_pgd2', False, 'baseline', 2, 8),
    ('c_pgd5', False, 'baseline', 5, 2),
    ('ab', True, 'uniform', 1, 8),
    ('ac_pgd2', True, 'baseline', 2, 8),
    ('ac_pgd5', True, 'baseline', 5, 2),
    ('bc_pgd2', False, 'uniform', 2, 8),
    ('bc_pgd5', False, 'uniform', 5, 2),
    ('abc_pgd2', True, 'uniform', 2, 8),
    ('abc_pgd5', True, 'uniform', 5, 2),
])
def test_proposed_presets_match_full_baseline_budget(variant, schedule, init, steps, alpha):
    baseline = load_config('configs/cifar10_baseline.yaml')
    proposed = load_config(f'proposed/cifar10_tdat_{variant}.yaml')
    assert proposed['training_entrypoint'] == 'proposed.train'
    assert proposed['attack_schedule']['enabled'] is schedule
    assert proposed['perturbation_init'] == init
    assert proposed['train_attack_steps'] == steps
    expected_train = dict(baseline['train'], alpha=alpha)
    assert proposed['train'] == expected_train
    for key in ('seed', 'model', 'data', 'feature_consistency', 'eval'):
        assert proposed[key] == baseline[key]


@pytest.mark.parametrize(('name', 'settings', 'message'), [
    ('attack_schedule', {'enabled': 'false'}, 'enabled'),
    ('attack_schedule', {'enabled': True}, 'warmup_epochs'),
    ('attack_schedule', {'enabled': True, 'warmup_epochs': 0}, 'warmup_epochs'),
])
def test_switch_validation(name, settings, message):
    config = load_config('configs/cifar10_baseline.yaml')
    config[name] = settings
    with pytest.raises(ValueError, match=rf'{name}\.{message}'):
        validate(config)


def test_init2_matches_warmup_draw_and_b_update_budget():
    config = load_config('proposed/cifar10_tdat_b_init2.yaml')
    warmup = load_config('proposed/cifar10_tdat_b_warmup.yaml')
    template = torch.empty(128, 3, 2, 2)
    def draw(settings):
        torch.manual_seed(0)
        return init_delta(template, *attack_budget(settings, 0), settings)
    assert torch.equal(draw(config), draw(warmup))
    assert all(attack_budget(config, epoch) == (8/255, 8/255) for epoch in range(110))


def test_small_sign_presets_start_identically_with_distinct_budgets():
    template = torch.empty(1024)
    draws = []
    for variant in ('sign_init2', 'sign_warmup'):
        config = load_config(f'proposed/cifar10_tdat_{variant}.yaml')
        budget = attack_budget(config, 0)
        torch.manual_seed(0)
        draws.append(init_delta(template, *budget, config))
        for epoch in range(110):
            radius = 8 if variant == 'sign_init2' else 2 + 6 * min(epoch / 10, 1)
            assert attack_budget(config, epoch) == pytest.approx((radius / 255,) * 2)
    assert torch.equal(*draws)
    torch.testing.assert_close(draws[0].unique(), torch.tensor([-2/255, 2/255]))


def test_removed_confidence_weight_is_rejected():
    config = load_config('configs/cifar10_baseline.yaml')
    config['confidence_weight'] = {'enabled': True, 'exponent': 2.0}
    with pytest.raises(ValueError, match='confidence_weight'):
        validate(config)


def test_attack_schedule_and_legacy_defaults():
    config = load_config('proposed/cifar10_tdat_a.yaml')
    for epoch, scale in [(0, 0), (1, 0.1), (5, 0.5), (10, 1), (11, 1)]:
        assert attack_budget(config, epoch) == pytest.approx((scale * 8/255,) * 2)
    ac_pgd5 = load_config('proposed/cifar10_tdat_ac_pgd5.yaml')
    assert attack_budget(ac_pgd5, 0) == pytest.approx((0, 0))
    assert attack_budget(ac_pgd5, 5) == pytest.approx((4/255, 1/255))
    assert attack_budget(ac_pgd5, 10) == pytest.approx((8/255, 2/255))
    baseline = load_config('configs/cifar10_baseline.yaml')
    assert attack_budget(baseline, 0) == (8/255, 8/255)
    baseline['attack_schedule'] = {'enabled': False}
    assert attack_budget(baseline, 0) == (8/255, 8/255)
    assert torch.count_nonzero(initialize_delta(torch.empty(2, 3), *attack_budget(config, 0))) == 0


def test_train_step_projects_carried_delta_under_schedule():
    config = load_config('proposed/cifar10_tdat_a.yaml')
    model = build_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    x = torch.full((2, 3, 32, 32), 0.5)
    y = torch.tensor([0, 1])
    carried = torch.full_like(x, 8/255)
    epoch = 5
    epsilon, _ = attack_budget(config, epoch)
    initial_passes = []
    hook = model.register_forward_hook(
        lambda _, args, output: initial_passes.append((args[0].detach(), output.detach()))
    )
    new_delta, losses = train_step(model, optimizer, x, y, carried, epoch, config)
    hook.remove()
    initial_input, _ = initial_passes[0]
    torch.testing.assert_close(initial_input, x + epsilon)
    assert new_delta.abs().max() <= epsilon
    assert all(torch.isfinite(torch.tensor(value)) for value in losses.values())
    assert losses['robust'] > 0
    assert all(parameter.grad is not None and parameter.grad.isfinite().all()
               for parameter in model.parameters())


def test_nonzero_warmup():
    config = load_config('proposed/cifar10_tdat_b_warmup.yaml')
    for epoch, value in [(0, 2), (5, 5), (10, 8), (109, 8)]:
        assert attack_budget(config, epoch) == pytest.approx((value / 255,) * 2)


@pytest.mark.parametrize('method', ['momentum', 'adam'])
def test_ascent_carries_gradient_history(method):
    config = load_config(f'proposed/cifar10_tdat_b_{method}.yaml')
    update = make_step(config).keywords['update']
    x = torch.tensor([0.5, 1.0])
    delta = update(x, torch.zeros_like(x), torch.ones_like(x), 0.1, 0.05)
    torch.testing.assert_close(delta, torch.tensor([0.05, 0.0]))
    changed = update(x, delta, torch.full_like(x, -0.2), 0.1, 0.05)
    direction = 1 if method == 'momentum' else ((0.09 - 0.02) / 0.19) / (
        (0.000999 + 0.00004) / (1 - 0.999**2))**0.5
    torch.testing.assert_close(changed, torch.tensor([0.05 + 0.05 * direction, 0.0]))
