"""An ensemble of independent tanh MLPs evaluated with batched matrix multiplies.

Member e's weights are drawn from its own generator seeded with its init seed, so a
member is identical whether it is trained alone or inside a larger ensemble. Losses
are summed over members; because members share no parameters, each member's gradient
(and its elementwise Adam/AdamW update) is exactly what it would be on its own.
"""
import math

import torch
from torch import nn


class EnsembleMLP(nn.Module):
    def __init__(self, seeds, width=50, depth=4, lower=(0.0, 0.0), upper=(1.0, 1.0)):
        super().__init__()
        self.seeds = [int(s) for s in seeds]
        sizes = [2] + [width] * depth + [1]
        weights = [[] for _ in range(len(sizes) - 1)]
        for seed in self.seeds:
            g = torch.Generator().manual_seed(seed)
            for i, (fan_in, fan_out) in enumerate(zip(sizes[:-1], sizes[1:])):
                std = math.sqrt(2.0 / (fan_in + fan_out))  # Xavier/Glorot normal
                weights[i].append(torch.randn(fan_in, fan_out, generator=g) * std)
        self.weights = nn.ParameterList([nn.Parameter(torch.stack(w)) for w in weights])
        self.biases = nn.ParameterList([nn.Parameter(torch.zeros(len(self.seeds), 1, n)) for n in sizes[1:]])
        self.register_buffer('lower', torch.tensor(lower, dtype=torch.float32))
        self.register_buffer('upper', torch.tensor(upper, dtype=torch.float32))

    @property
    def members(self):
        return len(self.seeds)

    def forward(self, X):
        """X: (E, N, 2) physical (x, t) -> u: (E, N)."""
        h = 2 * (X - self.lower) / (self.upper - self.lower) - 1
        last = len(self.weights) - 1
        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            h = torch.baddbmm(b, h, W)
            if i < last:
                h = torch.tanh(h)
        return h.squeeze(-1)
