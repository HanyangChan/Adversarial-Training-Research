import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .feature_flip import FeatureFlipAverage


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ChannelFlipAverage(FeatureFlipAverage):
    def __init__(self, model, stage):
        super().__init__(model, stage)
        self.model.requires_grad_(False).eval()
        channels = self.prefix[-1][-1].conv2.out_channels
        self.transform = nn.Conv2d(channels, channels, 1, bias=False)
        nn.init.dirac_(self.transform.weight)

    def flip_features(self, features):
        return self.transform(super().flip_features(features))

    def reconstruction_loss(self, x):
        return self.loss_terms(x, distill=False)[0]

    def loss_terms(self, x, distill):
        with torch.no_grad():
            source = self.encode(x)
            target = self.encode(x.flip((-1,)))
        predicted = self.flip_features(source)
        mse = F.mse_loss(predicted, target)
        if not distill:
            return mse, mse.new_zeros(())
        teacher = self._classify(target).softmax(dim=1)
        student = self._classify(predicted).log_softmax(dim=1)
        return mse, F.kl_div(student, teacher, reduction='batchmean')
