import torch
from torch.nn import BatchNorm2d
from torch.nn import functional as F


def uniform_start(x, epsilon):
    """Draw the initial perturbation inside the training Linf ball."""
    return torch.empty_like(x).uniform_(-epsilon, epsilon)


def projected_update(x, delta, gradient, epsilon, alpha):
    return project_delta(x, delta + alpha * gradient.detach().sign(), epsilon)


def project_delta(x, delta, epsilon):
    delta = delta.clamp(-epsilon, epsilon)
    return torch.maximum(torch.minimum(delta, 1 - x), -x).detach()


def refine_delta(model, x, delta, soft_targets, epsilon, alpha, extra_steps):
    """Continue ascent while preserving the two TDAT batch norm updates."""
    tracked_norms = [
        layer for layer in model.modules()
        if isinstance(layer, BatchNorm2d) and layer.training and layer.track_running_stats
    ]
    for layer in tracked_norms:
        layer.track_running_stats = False
    try:
        for _ in range(extra_steps):
            delta.requires_grad_(True)
            loss = F.cross_entropy(model(x + delta), soft_targets)
            gradient, = torch.autograd.grad(loss, delta)
            delta = projected_update(x, delta, gradient, epsilon, alpha)
    finally:
        for layer in tracked_norms:
            layer.track_running_stats = True
    return delta
