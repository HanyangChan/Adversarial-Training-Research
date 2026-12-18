import torch
from torch.nn import functional as F

from .feature_flip import FeatureFlipAverage


class FilterFlipAverage(FeatureFlipAverage):
    """Match each output channel to its closest reflected Layer3 filter."""

    def __init__(self, model):
        super().__init__(model, 3)
        weights = model.layer3[-1].conv2.weight.detach()
        original = F.normalize(weights.flatten(1))
        reflected = F.normalize(weights.flip(-1).flatten(1))
        similarity = original @ reflected.T
        self.register_buffer('matches', similarity.argmax(dim=1))

    def flip_features(self, features):
        return features.flip(-1).index_select(1, self.matches)
