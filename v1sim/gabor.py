"""
Gabor filter bank: a classical, hand-crafted model of V1 simple-cell
receptive fields. Each filter is tuned to a specific orientation and
spatial frequency, mimicking the orientation-selective responses first
characterized by Hubel & Wiesel.

Gabor function:
    g(x, y) = exp(-(x'^2 + gamma^2 * y'^2) / (2*sigma^2)) * cos(2*pi*x'/lambda + psi)

where x' = x*cos(theta) + y*sin(theta)
      y' = -x*sin(theta) + y*cos(theta)
"""

import numpy as np
import torch


def gabor_kernel(size, theta, sigma=4.0, lambd=10.0, gamma=0.5, psi=0.0):
    """
    Generate a single Gabor kernel.

    Args:
        size: kernel width/height in pixels (odd number recommended)
        theta: preferred orientation in radians (0 = vertical edges)
        sigma: std dev of the Gaussian envelope (controls RF size)
        lambd: wavelength of the sinusoidal carrier (spatial frequency = 1/lambd)
        gamma: spatial aspect ratio (ellipticity of the receptive field)
        psi: phase offset (0 = symmetric/even filter, pi/2 = odd filter)

    Returns:
        (size, size) numpy array, zero-mean, unit-energy normalized
    """
    half = size // 2
    y, x = np.meshgrid(
        np.arange(-half, half + 1), np.arange(-half, half + 1), indexing="ij"
    )

    x_theta = x * np.cos(theta) + y * np.sin(theta)
    y_theta = -x * np.sin(theta) + y * np.cos(theta)

    envelope = np.exp(-(x_theta**2 + (gamma**2) * y_theta**2) / (2 * sigma**2))
    carrier = np.cos(2 * np.pi * x_theta / lambd + psi)
    kernel = envelope * carrier

    # zero-mean so the filter doesn't respond to uniform illumination
    kernel -= kernel.mean()
    # unit energy so response magnitudes are comparable across filters
    norm = np.sqrt((kernel**2).sum())
    if norm > 1e-8:
        kernel /= norm

    return kernel.astype(np.float32)


class GaborBank(torch.nn.Module):
    """
    A bank of Gabor filters spanning multiple orientations (and optionally
    multiple spatial frequencies / phases), implemented as a fixed
    (non-trainable) Conv2d layer. This is the "ground truth" hand-designed
    V1 simple-cell population we'll compare a learned model against.
    """

    def __init__(
        self,
        kernel_size=15,
        n_orientations=8,
        spatial_frequencies=(6.0, 10.0),
        phases=(0.0, np.pi / 2),
        sigma=4.0,
        gamma=0.5,
    ):
        super().__init__()
        self.kernel_size = kernel_size
        self.orientations = np.linspace(0, np.pi, n_orientations, endpoint=False)
        self.spatial_frequencies = spatial_frequencies
        self.phases = phases

        kernels = []
        meta = []  # (theta, lambd, psi) per output channel, for analysis later
        for theta in self.orientations:
            for lambd in spatial_frequencies:
                for psi in phases:
                    k = gabor_kernel(kernel_size, theta, sigma=sigma, lambd=lambd, gamma=gamma, psi=psi)
                    kernels.append(k)
                    meta.append({"theta": theta, "lambda": lambd, "psi": psi})

        weight = torch.tensor(np.stack(kernels))[:, None, :, :]  # (C_out, 1, H, W)
        self.register_buffer("weight", weight)
        self.meta = meta
        self.n_filters = weight.shape[0]

        self.conv = torch.nn.Conv2d(
            in_channels=1,
            out_channels=self.n_filters,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            bias=False,
        )
        with torch.no_grad():
            self.conv.weight.copy_(weight)
        for p in self.conv.parameters():
            p.requires_grad = False

    def forward(self, x):
        """
        x: (B, 1, H, W) grayscale image batch
        returns: (B, n_filters, H, W) simple-cell linear responses
        """
        return self.conv(x)

    def complex_cell_response(self, x):
        """
        Combine even/odd phase pairs (quadrature) to get phase-invariant
        'complex cell' style energy responses: sqrt(even^2 + odd^2).
        Assumes phases=(0, pi/2) so filters come in even/odd pairs.
        """
        assert len(self.phases) == 2, "complex_cell_response needs exactly 2 phases"
        linear = self.forward(x)  # (B, C, H, W)
        even = linear[:, 0::2, :, :]
        odd = linear[:, 1::2, :, :]
        return torch.sqrt(even**2 + odd**2 + 1e-8)
