from tdat.config import validate as validate_baseline


def _validate_switch(config, name, parameter, is_valid, requirement):
    block = config.get(name, {})
    if not isinstance(block, dict):
        raise ValueError(f'{name} must be a mapping')
    enabled = block.get('enabled', False)
    if type(enabled) is not bool:
        raise ValueError(f'{name}.enabled must be a boolean')
    if (enabled or parameter in block) and not is_valid(block.get(parameter)):
        raise ValueError(f'{name}.{parameter} must be {requirement}')


def validate(config):
    validate_baseline(config)
    if 'confidence_weight' in config:
        raise ValueError('confidence_weight was removed; use attack_schedule (A), perturbation_init (B), and train_attack_steps (C)')
    if config.get('perturbation_init', 'baseline') not in ('baseline', 'uniform'):
        raise ValueError('perturbation_init must be baseline or uniform')
    attack_steps = config.get('train_attack_steps', 1)
    if 'initial_epsilon' in config:
        radius = config['initial_epsilon']
        if config.get('attack_schedule', {}).get('enabled'):
            raise ValueError('initial_epsilon requires a fixed attack budget')
        if type(radius) not in (int, float) or not 0 <= radius <= config['train']['epsilon']:
            raise ValueError('initial_epsilon must be between 0 and train.epsilon')
    if type(attack_steps) is not int or attack_steps < 1:
        raise ValueError('train_attack_steps must be a positive integer')
    _validate_switch(config, 'attack_schedule', 'warmup_epochs',
                     lambda value: type(value) is int and value > 0,
                     'a positive integer')
    start = config.get('attack_schedule', {}).get('start_fraction', 0.0)
    if type(start) not in (int, float) or not 0 <= start <= 1:
        raise ValueError('attack_schedule.start_fraction must be between 0 and 1')
    method = config.get('perturbation_optimizer', 'sign')
    if method not in ('sign', 'momentum', 'adam'):
        raise ValueError('unknown perturbation_optimizer')
    if method != 'sign' and attack_steps != 1:
        raise ValueError('perturbation_optimizer requires train_attack_steps: 1')
    return config
