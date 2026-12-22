"""Single-branch periodic CNN for scalar or vector fields."""
import torch
from torch import nn


class ThermForceNEEP(nn.Module):
    def __init__(self, radius, channels=2, width=64, depth=3):
        super().__init__()
        if depth < 1 or radius < 0:
            raise ValueError("Require depth >= 1 and radius >= 0")
        self.channels = channels
        layers = [nn.Conv2d(channels, width, 2*radius+1, padding=radius,
                            padding_mode="circular"), nn.ELU()]
        for _ in range(depth-1):
            layers.extend([nn.Conv2d(width, width, 1), nn.ELU()])
        layers.append(nn.Conv2d(width, channels, 1))
        self.force = nn.Sequential(*layers)

    def forward(self, pair, return_maps=False):
        if pair.ndim == 4:
            pair = pair.unsqueeze(2)
        if pair.ndim != 5 or pair.shape[1:3] != (2, self.channels):
            raise ValueError("Expected [batch, 2, channels, height, width]")
        x, y = pair.unbind(1)
        local = (self.force((x+y)*0.5) * (y-x)).sum(1)
        return local if return_maps else local.sum((-2,-1))

    def loss(self, pair):
        return 4 * torch.expm1(-0.5 * self(pair)).mean()
