"""
Visual stimulus generators.

- grating(): sinusoidal drifting-grating-style stimulus at a given
  orientation/frequency/phase/contrast, the standard tool for measuring
  orientation tuning curves in visual neuroscience experiments.
- random_patch(): unstructured noise patch (control stimulus).
- natural_patches(): patches sampled from procedurally generated
  1/f noise images, used as a cheap stand-in for "natural image
  statistics" to train the learnable filters on (real V1 orientation
  tuning emerges from exactly this kind of input statistics).
"""

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter


def grating(size, theta, spatial_freq=0.1, phase=0.0, contrast=1.0):
    """
    Generate a single sinusoidal grating image.

    Args:
        size: image width/height in pixels
        theta: orientation in radians
        spatial_freq: cycles per pixel
        phase: phase offset in radians
        contrast: multiplies the [-1, 1] sinusoid amplitude

    Returns:
        (size, size) float32 numpy array, values roughly in [-contrast, contrast]
    """
    half = size // 2
    y, x = np.meshgrid(
        np.arange(-half, half + 1)[:size], np.arange(-half, half + 1)[:size], indexing="ij"
    )
    x_theta = x * np.cos(theta) + y * np.sin(theta)
    img = contrast * np.sin(2 * np.pi * spatial_freq * x_theta + phase)
    return img.astype(np.float32)


def grating_batch(size, orientations, spatial_freq=0.1, phase=0.0, contrast=1.0):
    """
    Build a batch of gratings, one per orientation. Handy for sweeping
    orientation to build a tuning curve in a single forward pass.

    Returns: torch.Tensor (n_orientations, 1, size, size)
    """
    imgs = [grating(size, th, spatial_freq, phase, contrast) for th in orientations]
    arr = np.stack(imgs)[:, None, :, :]
    return torch.from_numpy(arr)


def random_patch(size, batch=1):
    """Uniform noise control stimulus, (batch, 1, size, size)."""
    return torch.rand(batch, 1, size, size) * 2 - 1


def _rotated_rect_corners(cx, cy, w, h, angle_rad):
    corners = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    rot = np.array([[c, -s], [s, c]])
    pts = corners @ rot.T
    pts[:, 0] += cx
    pts[:, 1] += cy
    return [tuple(p) for p in pts]


def _dead_leaves_image(size, rng, n_shapes=250):
    """
    "Dead leaves" model: randomly sized, positioned, oriented, and
    shaded rectangles are drawn on top of each other (later ones
    occluding earlier ones), the same way falling leaves pile up.
    This is a standard synthetic stand-in for natural images in vision
    science -- unlike pure 1/f noise (which is Gaussian and isotropic),
    dead-leaves images have genuine sharp, oriented, localized edges
    from occlusion boundaries. That non-Gaussian edge structure is
    exactly what sparse coding needs to discover oriented filters.
    """
    # supersample at 4x then downsample with anti-aliasing -- drawing
    # rotated polygons at native resolution leaves jagged, single-pixel
    # staircase edges; those high-frequency artifacts would otherwise
    # dominate the whitening step and give us corner/noise filters
    # instead of genuine oriented edge filters
    ss = 4
    big = size * ss
    canvas = Image.new("F", (big, big), 0.5)
    draw = ImageDraw.Draw(canvas)
    for _ in range(n_shapes):
        w = rng.uniform(big * 0.15, big * 0.9)
        h = rng.uniform(big * 0.03, big * 0.25)
        cx = rng.uniform(0, big)
        cy = rng.uniform(0, big)
        angle = rng.uniform(0, np.pi)
        gray = float(rng.uniform(0.0, 1.0))
        pts = _rotated_rect_corners(cx, cy, w, h, angle)
        draw.polygon(pts, fill=gray)

    canvas = canvas.resize((size, size), Image.BOX)
    img = np.array(canvas, dtype=np.float32)
    img -= img.mean()
    std = img.std()
    if std > 1e-8:
        img /= std
    return img


def _whiten(img, sigma=2.5):
    """
    Simple center-surround whitening: subtract a blurred (low-frequency)
    copy of the image from itself, i.e. a difference-of-Gaussians
    high-pass filter. This is a crude model of retinal/LGN
    center-surround processing, which biologically precedes V1 and,
    practically, is what makes sparse coding on image patches converge
    to sharp oriented filters instead of blurry low-frequency blobs
    (Olshausen & Field whiten their training patches for the same reason).
    """
    blurred = gaussian_filter(img, sigma=sigma)
    hp = img - blurred
    std = hp.std()
    if std > 1e-8:
        hp = hp / std
    return hp.astype(np.float32)


def natural_patches(patch_size, n_patches, source_size=128, seed=None, whiten=True):
    """
    Sample random patches from procedurally generated dead-leaves images
    as a stand-in for natural image training data (see _dead_leaves_image).
    Applies retina/LGN-style whitening by default (see _whiten).

    Returns: torch.Tensor (n_patches, 1, patch_size, patch_size)
    """
    rng = np.random.default_rng(seed)
    n_source_images = max(1, n_patches // 64)
    sources = [_dead_leaves_image(source_size, rng) for _ in range(n_source_images)]
    if whiten:
        sources = [_whiten(s) for s in sources]

    patches = []
    for _ in range(n_patches):
        img = sources[rng.integers(0, len(sources))]
        r = rng.integers(0, source_size - patch_size)
        c = rng.integers(0, source_size - patch_size)
        patch = img[r : r + patch_size, c : c + patch_size]
        patches.append(patch)

    arr = np.stack(patches)[:, None, :, :]
    return torch.from_numpy(arr.astype(np.float32))
