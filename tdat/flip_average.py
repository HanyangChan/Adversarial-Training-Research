from torch import nn


class FlipAverage(nn.Module):
    """Average logits across both horizontal orientations with shared weights."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return (self.model(x) + self.model(x.flip((-1,)))) * 0.5
