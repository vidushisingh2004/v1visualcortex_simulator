# V1 Visual Cortex Simulator

A PyTorch-based computational model of the primary visual cortex (V1), comparing
**hand-designed** orientation-selective receptive fields (Gabor filters) against
receptive fields that **emerge from training** on natural-image-like statistics
under a sparsity constraint — the same phenomenon documented in
[Olshausen & Field, 1996](https://www.nature.com/articles/381607a0), which
showed that V1-like oriented filters fall out of sparse coding without ever being
told to look like edge detectors.

## Motivation

Hubel & Wiesel's classic experiments showed that V1 simple cells respond
selectively to bars/edges at specific orientations. There are two very different
ways to build a computational model that reproduces this:

1. **Hand-design it.** Gabor functions are a well-known mathematical fit to
   measured V1 receptive fields — bake the orientation tuning in directly.
2. **Learn it.** Give a population of filters no orientation prior at all, only
   a reconstruction objective and a sparsity constraint, and train on images
   with natural edge statistics. See what happens.

This project builds both and compares them quantitatively.

## Results

### 1. Receptive fields: hand-designed vs. emergent

**Gabor filter bank** (8 orientations, hand-designed):

![Gabor filters](outputs/gabor_filters.png)

**Learned filters** (32 units, sparse coding on synthetic natural images, with
dead-unit reinitialization — see below):

![Learned filters](outputs/learned_filters.png)

Most learned filters converge to clean oriented edge/bar detectors spanning a
range of angles — nobody specified orientation anywhere in the training
objective. This is the core result: orientation selectivity is not something
you have to design into a visual system, it's something that falls out of
(a) images with sharp edges and (b) a sparsity constraint on neural activity.

### 2. Orientation tuning curves

Measured by sweeping grating stimuli across 0–180° and recording each
filter's response (the computational analogue of single-unit
electrophysiology):

![Tuning curves](outputs/tuning_curves.png)

**Population summary** — orientation coverage and selectivity index (OSI)
across the whole filter population:

![Population summary](outputs/population_summary.png)

| Model | Mean OSI | OSI range |
|---|---|---|
| Gabor (hand-designed, n=8) | ~0.97 | [0.95, 1.00] |
| Learned (emergent, n=32) | ~0.80 | [0.13, 0.97] |

An OSI of 1.0 means the filter responds *only* to its preferred orientation
and not at all to the orthogonal one; 0.0 means no orientation preference.
Real V1 neurons typically show OSI in the 0.5–0.9 range — the learned
population's mean lands right in that biologically realistic range despite
having no orientation information anywhere in its training signal. (A
handful of learned units still land near OSI 0, typically the ones that
never fully specialized during training — see "dead units" below.)

### 3. Simple vs. complex cells (F1/F0 classification)

V1 doesn't just contain simple cells — roughly half of V1 neurons are
**complex cells**, which respond to an oriented edge regardless of its exact
position/phase within the receptive field (built biologically by pooling
several simple cells with the same orientation but different phases —
the "energy model," Adelson & Bergen 1985). The standard way to tell them
apart experimentally (Skottun et al., 1991) is the **F1/F0 modulation
ratio**: present a grating and sweep its phase, then compare the size of the
response's phase-locked (F1) component to its mean/DC (F0) component.
F1/F0 > 1 → simple cell; F1/F0 < 1 → complex cell.

We compute this for both models under two response modes: a **simple mode**
(raw linear filter response, half-wave rectified — a firing rate can't go
negative) and a **complex mode** (local spatial energy pooling over one
grating period — see `v1sim/complex_cell.py`):

![Phase response curves](outputs/phase_response_curves.png)

![F1/F0 summary](outputs/f1f0_summary.png)

| Mode | Gabor F1/F0 | Learned F1/F0 |
|---|---|---|
| Simple (linear + rectified) | 1.591 | 1.570 |
| Complex (energy pooled) | 0.000 | 0.000 |

The simple-mode ratio (≈1.59) matches the textbook theoretical value for a
half-wave-rectified sinusoid (π/2 ≈ 1.571) almost exactly, which is a nice
sanity check that the measurement pipeline itself is correct. The
complex-mode ratio drops to (numerically) zero: pooling energy over a full
grating period gives perfect phase invariance, exactly as the energy model
predicts.

### 4. Dead-unit reinitialization

In sparse coding, some filters can get "stuck" near their random
initialization, never winning enough activation to specialize (a "dead
atom," well known in dictionary learning). `train.py` tracks each filter's
exponential-moving-average activation and periodically reseeds badly
underactive filters directly from a random data patch (rather than random
noise, which converges faster) and clears their Adam momentum. This is on
by default in `run_demo.py`'s 32-unit run.

## Method details

- **Gabor bank** (`v1sim/gabor.py`): standard Gabor function
  `exp(-(x'²+γ²y'²)/2σ²) · cos(2πx'/λ + ψ)`, implemented as a fixed
  (non-trainable) `Conv2d` layer.
- **Stimuli** (`v1sim/stimuli.py`):
  - Sinusoidal gratings for tuning-curve and phase-response measurement.
  - A **dead-leaves model** (randomly placed, rotated, shaded rectangles,
    supersampled + anti-aliased) as a synthetic stand-in for natural images —
    it reproduces the sharp, oriented occlusion edges of real photos without
    needing an external image dataset.
  - Retina/LGN-style **whitening** (difference-of-Gaussians high-pass) applied
    before training, matching the preprocessing in the original Olshausen &
    Field experiments.
- **Learned model** (`v1sim/v1_model.py`, `v1sim/train.py`): a single `Conv2d`
  layer trained as a tied-weight sparse autoencoder — reconstruct image
  patches as a sparse combination of learned filters
  (`loss = ||image - recon||² + λ·||code||₁`), with filter norms renormalized
  after every step so sparsity can't be cheated by shrinking filter energy,
  and dead-unit reinitialization (see above) to keep the whole population
  useful.
- **Complex cells** (`v1sim/complex_cell.py`): local spatial energy pooling
  (`sqrt` of a locally-averaged squared response map) on top of any simple
  linear filter — phase shift of a periodic grating is mathematically
  equivalent to a spatial shift, so pooling over one grating period
  approximates pooling over an explicit phase-shifted filter bank.
- **Analysis** (`v1sim/analysis.py`): orientation tuning curves via grating
  sweeps, preferred-orientation extraction, orientation selectivity index
  (OSI), and the F1/F0 simple/complex classification test.

## Project structure

```
v1_simulator/
├── v1sim/
│   ├── gabor.py         # hand-designed Gabor filter bank
│   ├── stimuli.py        # gratings + synthetic natural-image patches
│   ├── v1_model.py       # learnable V1 filter layer
│   ├── train.py          # sparse-coding training loop + dead-unit reinit
│   ├── complex_cell.py   # local energy pooling (complex-cell model)
│   └── analysis.py       # tuning curves, OSI, F1/F0 classification
├── run_demo.py            # end-to-end: build, train, analyze, plot
├── requirements.txt
└── outputs/               # generated figures + saved model weights
```

## Running it

```bash
pip install -r requirements.txt
python run_demo.py
```

Regenerates all filters, retrains the learned model from scratch, and
reproduces every number and figure in this README under `outputs/`.

## References

- Hubel, D. H., & Wiesel, T. N. (1962). Receptive fields, binocular
  interaction and functional architecture in the cat's visual cortex.
- Olshausen, B. A., & Field, D. J. (1996). Emergence of simple-cell receptive
  field properties by learning a sparse code for natural images. *Nature*.
- Jones, J. P., & Palmer, L. A. (1987). An evaluation of the two-dimensional
  Gabor filter model of simple receptive fields in cat striate cortex.
- Adelson, E. H., & Bergen, J. R. (1985). Spatiotemporal energy models for
  the perception of motion.
- Skottun, B. C., et al. (1991). Classifying simple and complex cells on the
  basis of response modulation.
