from tdat.core import train_step as baseline_train_step
from tdat.training_attack import projected_update

from .attack_schedule import attack_budget


def train_step(model, optimizer, x, y, delta, epoch, config, *, update=projected_update):
    budget = None
    if config.get('attack_schedule', {}).get('enabled', False):
        budget = attack_budget(config, epoch)
    return baseline_train_step(model, optimizer, x, y, delta, epoch, config,
                               budget=budget,
                               attack_steps=config.get('train_attack_steps', 1), update=update)
