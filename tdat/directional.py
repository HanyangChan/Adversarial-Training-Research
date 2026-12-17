"""Fixed directed class margin and row-normalized confusion diagnostics."""
import math
import torch


def validate_direction(settings):
    source, rival = settings['source'], settings['rival']
    if any(type(k) is not int or not 0 <= k < 10 for k in (source, rival)) or source == rival:
        raise ValueError('Expected two different CIFAR-10 class indices')
    for key in ('margin', 'weight'):
        if not math.isfinite(settings[key]) or settings[key] <= 0:
            raise ValueError(f'{key} must be finite and positive')


def margin_loss(logits, labels, settings):
    source, rival = settings['source'], settings['rival']
    shortfall = (settings['margin'] - logits[:, source] + logits[:, rival]).relu()
    return (shortfall * labels.eq(source)).mean()


def add_predictions(matrix, labels, predictions):
    bins = 10 * labels.detach().cpu() + predictions.detach().cpu()
    matrix += torch.bincount(bins, minlength=100).reshape(10, 10)


def error_rates(matrix):
    totals = matrix.sum(1, keepdim=True)
    if (totals == 0).any():
        raise ValueError('Each class needs evaluation examples')
    return matrix.double() / totals


def select_pair(matrix):
    rates = error_rates(matrix)
    gap = rates - rates.T
    if gap.max() <= 0:
        return None
    return divmod(int(gap.argmax()), 10)
