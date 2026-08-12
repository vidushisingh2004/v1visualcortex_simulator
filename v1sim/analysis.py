"""
Analysis tools: measure orientation tuning curves for any V1-style model
(GaborBank or LearnedV1) by sweeping grating orientation and recording
each filter's response. This is the computational analogue of the
classic single-unit electrophysiology experiment (present a bar/grating
at many angles, record firing rate, plot tuning curve) that originally
established V1 orientation selectivity (Hubel & Wiesel, 1959/1962).
"""

import numpy as np
import torch
import torch.nn.functional as F

from v1sim.stimuli import grating_batch


def orientation_tuning_curve(model, kernel_size, n_test_orientations=36, spatial_freq=0.12, n_phases=8):
    """
    Sweep orientation (0 to pi) and phase, present each grating to the
    model, and record each filter's peak response magnitude across
    phase (to approximate a phase-invariant "complex cell" style tuning
    curve, since a simple linear filter's response depends heavily on
    stimulus phase alignment).

    Returns:
        orientations: (n_test_orientations,) array in radians
        responses: (n_filters, n_test_orientations) array, response
                   magnitude at the center pixel of the feature map
    """
    orientations = np.linspace(0, np.pi, n_test_orientations, endpoint=False)
    phases = np.linspace(0, 2 * np.pi, n_phases, endpoint=False)

    n_filters = model.weight.shape[0]
    responses = np.zeros((n_filters, n_test_orientations))

    center = kernel_size // 2
    with torch.no_grad():
        for i, theta in enumerate(orientations):
            best_per_filter = np.zeros(n_filters)
            for phase in phases:
                stim = grating_batch(kernel_size, [theta], spatial_freq=spatial_freq, phase=phase)
                out = F.conv2d(stim, model.weight, padding=0)  # (1, n_filters, 1, 1)
                resp = out[0, :, 0, 0].numpy()
                best_per_filter = np.maximum(best_per_filter, np.abs(resp))
            responses[:, i] = best_per_filter

    return orientations, responses


def preferred_orientations(orientations, responses):
    """Argmax preferred orientation (radians) per filter."""
    idx = responses.argmax(axis=1)
    return orientations[idx]


def orientation_selectivity_index(responses):
    """
    OSI = (R_pref - R_orth) / (R_pref + R_orth), a standard neuroscience
    metric: 1.0 = perfectly orientation-selective, 0.0 = no selectivity
    (responds equally to all orientations).
    """
    n_filters, n_oris = responses.shape
    osi = np.zeros(n_filters)
    for f in range(n_filters):
        pref_idx = responses[f].argmax()
        orth_idx = (pref_idx + n_oris // 2) % n_oris
        r_pref = responses[f, pref_idx]
        r_orth = responses[f, orth_idx]
        osi[f] = (r_pref - r_orth) / (r_pref + r_orth + 1e-8)
    return osi


def f1_f0_modulation_ratio(response_vs_phase):
    """
    Classic simple/complex cell classification metric (Skottun et al.,
    1991): given a neuron/filter's response measured at many stimulus
    phases (one full grating cycle), decompose the response-vs-phase
    curve into its DC component (F0, mean response) and its first
    Fourier harmonic amplitude (F1, how strongly response modulates at
    the stimulus's own temporal frequency as phase sweeps).

    F1/F0 > 1  -> response strongly modulates with stimulus phase
                  -> "simple cell" (behaves like a linear filter)
    F1/F0 < 1  -> response is roughly constant across phase
                  -> "complex cell" (phase/position invariant)

    Args:
        response_vs_phase: (n_filters, n_phases) array, response
            magnitude at each of n_phases evenly spaced phases over
            one full cycle (0 to 2*pi)

    Returns:
        f1f0: (n_filters,) array of F1/F0 ratios
    """
    n_filters, n_phases = response_vs_phase.shape
    f0 = response_vs_phase.mean(axis=1)
    fft = np.fft.rfft(response_vs_phase, axis=1)
    f1 = (2.0 / n_phases) * np.abs(fft[:, 1])
    return f1 / (f0 + 1e-8)


def measure_phase_response(model, kernel_size, preferred_orientations, spatial_freq=0.1,
                            n_phases=16, image_size=64, pool_size=None, use_energy=False):
    """
    For each filter, present a full-field grating at that filter's own
    preferred orientation, sweep phase over one full cycle, and record
    the response at the center of the feature map. Used to build
    response-vs-phase curves for f1_f0_modulation_ratio.

    If use_energy is True, records the local-energy (complex-cell-style,
    see complex_cell.py) response instead of the raw linear response.
    A ReLU is applied to the linear (simple) response first, matching
    the biological fact that firing rates can't go negative -- without
    this, a zero-mean linear filter's phase curve has ~zero DC and the
    ratio is degenerate.
    """
    from v1sim.stimuli import grating
    from v1sim.complex_cell import complex_energy_map

    n_filters = model.weight.shape[0]
    phases = np.linspace(0, 2 * np.pi, n_phases, endpoint=False)
    responses = np.zeros((n_filters, n_phases))
    center = image_size // 2

    if pool_size is None:
        pool_size = max(3, int(round(1.0 / spatial_freq)))

    with torch.no_grad():
        for p_idx, phase in enumerate(phases):
            imgs = np.stack(
                [grating(image_size, theta, spatial_freq=spatial_freq, phase=phase) for theta in preferred_orientations]
            )
            # each filter gets its OWN grating image (its own preferred orientation),
            # so run each filter against its matching image individually
            for f_idx in range(n_filters):
                img_t = torch.from_numpy(imgs[f_idx])[None, None, :, :]
                if use_energy:
                    resp_map = complex_energy_map(model, img_t, pool_size)
                else:
                    resp_map = F.relu(model(img_t))
                responses[f_idx, p_idx] = resp_map[0, f_idx, center, center].item()

    return phases, responses
