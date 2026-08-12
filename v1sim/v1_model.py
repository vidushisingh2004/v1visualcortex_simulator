"""
Two V1 models sharing the same interface so they can be compared
apples-to-apples:

1. GaborBank (hand-designed, see gabor.py)
2. LearnedV1 (a plain Conv2d layer with the same kernel size / channel
   count, whose weights are *learned* via sparse-coding-style training
   on natural-image-statistics patches, rather than hand-specified)

The scientific question this setup answers: do orientation-selective,
localized, edge-like receptive fields emerge from generic training on
natural image statistics -- or do you have to hand-design them? (Answer,
per Olshausen & Field 1996: they emerge, provided you enforce sparsity.)
"""

import torch
import torch.nn as nn


class LearnedV1(nn.Module):
    """
    A learnable stand-in for the V1 simple-cell population: a single
    Conv2d layer, initialized randomly, whose filters are shaped purely
    by training (see train.py) rather than hand-designed Gabor math.
    """

    def __init__(self, kernel_size=15, n_filters=16, in_channels=1):
        super().__init__()
        self.kernel_size = kernel_size
        self.n_filters = n_filters
        self.conv = nn.Conv2d(
            in_channels, n_filters, kernel_size, padding=kernel_size // 2, bias=False
        )
        # small init so early training is stable
        nn.init.normal_(self.conv.weight, mean=0.0, std=0.05)

    def forward(self, x):
        return self.conv(x)

    @property
    def weight(self):
        """Match GaborBank's `.weight` access pattern for shared analysis code."""
        return self.conv.weight.detach()
