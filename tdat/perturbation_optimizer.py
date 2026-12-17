import torch

from .training_attack import project_delta


class PerturbationAscent:
    """Carry gradient moments by batch slot for one training run."""

    def __init__(self, method):
        if method not in ('momentum', 'adam'):
            raise ValueError(f'Unknown ascent method: {method}')
        self.method = method
        self.first = None
        self.second = None
        self.steps = 0

    @torch.no_grad()
    def __call__(self, x, delta, gradient, epsilon, alpha):
        if self.first is None:
            self.first = torch.zeros_like(gradient)
            if self.method == 'adam':
                self.second = torch.zeros_like(gradient)
        self.steps += 1
        self.first.lerp_(gradient, 0.1)
        if self.method == 'momentum':
            direction = self.first.sign()
        else:
            self.second.mul_(0.999).addcmul_(gradient, gradient, value=0.001)
            mean = self.first / (1 - 0.9 ** self.steps)
            variance = self.second / (1 - 0.999 ** self.steps)
            direction = mean / (variance.sqrt() + 1e-8)
        return project_delta(x, delta + alpha * direction, epsilon)
