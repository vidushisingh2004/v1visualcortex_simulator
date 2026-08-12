"""
Complex cell model: local energy pooling on top of simple-cell linear
filters.

Biologically, complex cells (unlike simple cells) respond to an
oriented edge/grating regardless of its exact spatial phase/position
within the receptive field -- they're built (per the classic "energy
model", Adelson & Bergen 1985) by pooling the squared responses of
simple cells with the same orientation but different phases.

We approximate that here with local *spatial* pooling of a single
linear filter's squared response map. This works because, for a
periodic grating stimulus, shifting stimulus phase is mathematically
identical to shifting the stimulus spatially -- so pooling energy over
a spatial neighborhood spanning roughly one grating period achieves
approximately the same phase invariance as pooling over an explicit
bank of phase-shifted filters, without requiring us to have learned
clean quadrature pairs.
"""

import torch
import torch.nn.functional as F


def simple_response_map(model, image):
    """Linear (simple-cell) response map: (B, n_filters, H, W)."""
    return model(image)


def complex_energy_map(model, image, pool_size):
    """
    Complex-cell-style response map: local energy (sqrt of locally
    pooled squared linear response), same shape as simple_response_map.

    pool_size should be set to roughly one spatial period of the
    stimulus (1 / spatial_freq in pixels) for good phase invariance.
    """
    linear = model(image)
    squared = linear**2
    pool_size = max(1, int(pool_size))
    if pool_size % 2 == 0:
        pool_size += 1
    pooled = F.avg_pool2d(
        squared, kernel_size=pool_size, stride=1, padding=pool_size // 2, count_include_pad=False
    )
    return torch.sqrt(pooled + 1e-8)
