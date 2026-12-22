"""Quadratic ThermForceNEEP for scalar periodic AMB fields."""
import torch
from torch import nn


class ThermForceNEEP(nn.Module):
    """Single dense receptive field, signed quadratic readout, extensive score."""
    def __init__(self, radius, width=8):
        super().__init__()
        self.filters = nn.Conv2d(1, width, 2*radius+1, padding=radius,
                                 padding_mode="circular", bias=False)
        self.readout = nn.Conv2d(width, 1, 1, bias=False)

    def forward(self, pair, return_maps=False):
        if pair.ndim != 4 or pair.shape[1] != 2:
            raise ValueError("Expected [batch, 2, height, width]")
        mid = pair.mean(1, keepdim=True)
        delta = pair[:, 1:] - pair[:, :1]
        force = self.readout(self.filters(mid).square())
        local = force * delta
        return local if return_maps else local.sum((1, 2, 3))

    def loss(self, pair):
        return 4 * torch.expm1(-0.5 * self(pair)).mean()
