from functools import partial

from tdat.perturbation_optimizer import PerturbationAscent
from tdat.core import initialize_delta
from tdat.train import main as run_training
from tdat.training_attack import uniform_start

from .attack_schedule import attack_budget
from .config import validate
from .core import train_step


def init_delta(x, epsilon, alpha, config):
    if 'initial_epsilon' in config:
        epsilon = alpha = config['initial_epsilon'] / 255
    if config.get('perturbation_init') == 'uniform':
        return uniform_start(x, epsilon)
    return initialize_delta(x, epsilon, alpha)


def make_step(config):
    method = config.get('perturbation_optimizer', 'sign')
    if method == 'sign':
        return train_step
    return partial(train_step, update=PerturbationAscent(method))


def main():
    run_training(validate_config=validate, step=train_step, epoch_budget=attack_budget,
                 entrypoint='proposed.train', init_delta=init_delta, step_factory=make_step)


if __name__ == '__main__':
    main()
