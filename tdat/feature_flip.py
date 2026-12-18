from torch import nn
from torch.nn import functional as F


class FeatureFlipAverage(nn.Module):
    """Average logits after branching at a CIFAR ResNet stage."""

    def __init__(self, model, stage):
        super().__init__()
        self.model = model
        if stage not in (1, 2, 3, 4):
            raise ValueError("stage must be 1, 2, 3, or 4")
        stages = (model.layer1, model.layer2, model.layer3, model.layer4)
        self.prefix = stages[:stage]
        self.suffix = stages[stage:]

    def _classify(self, features):
        for layer in self.suffix:
            features = layer(features)
        pooled = F.avg_pool2d(features, 4)
        return self.model.linear(pooled.flatten(1))

    def encode(self, x):
        model = self.model
        features = F.relu(model.bn1(model.conv1(x)))
        for layer in self.prefix:
            features = layer(features)
        return features

    def flip_features(self, features):
        return features.flip((-1,))

    def forward(self, x):
        features = self.encode(x)
        return (self._classify(features) + self._classify(self.flip_features(features))) * 0.5


class Layer3FlipAverage(FeatureFlipAverage):
    def __init__(self, model):
        super().__init__(model, 3)
