"""
End-to-end demo: builds the Gabor V1 model, trains the learned V1 model
via sparse coding, runs orientation-tuning analysis on both, and saves
all figures to outputs/.

Usage:
    python run_demo.py
"""

import os
import numpy as np
import torch
import matplotlib.pyplot as plt

from v1sim.gabor import GaborBank
from v1sim.v1_model import LearnedV1
from v1sim.train import train_learned_v1
from v1sim.analysis import (
    orientation_tuning_curve,
    preferred_orientations,
    orientation_selectivity_index,
    f1_f0_modulation_ratio,
    measure_phase_response,
)

OUT = "outputs"
os.makedirs(OUT, exist_ok=True)

KERNEL_SIZE = 15
N_ORIENTATIONS_GABOR = 8
N_LEARNED_FILTERS = 32


def plot_filter_grid(weights, title, path, ncols=8):
    n = weights.shape[0]
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2 * ncols, 2.2 * nrows))
    axes = np.array(axes).reshape(nrows, ncols)
    for i in range(nrows * ncols):
        ax = axes.flat[i]
        if i < n:
            ax.imshow(weights[i, 0], cmap="gray")
        ax.axis("off")
    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close(fig)


def main():
    print("=== 1. Building hand-designed Gabor V1 model ===")
    gabor = GaborBank(
        kernel_size=KERNEL_SIZE,
        n_orientations=N_ORIENTATIONS_GABOR,
        spatial_frequencies=(10.0,),
        phases=(0.0,),
    )
    plot_filter_grid(
        gabor.weight.numpy(), "Gabor filter bank (hand-designed)", f"{OUT}/gabor_filters.png"
    )

    print("=== 2. Training learned V1 model via sparse coding ===")
    learned, history = train_learned_v1(
        kernel_size=KERNEL_SIZE,
        n_filters=N_LEARNED_FILTERS,
        patch_size=KERNEL_SIZE,
        n_steps=4000,
        lr=5e-3,
        l1_weight=0.08,
        seed=0,
        reinit_dead_units=True,
    )
    torch.save(learned.state_dict(), f"{OUT}/learned_v1.pt")
    plot_filter_grid(
        learned.weight.numpy(), "Learned V1 filters (emergent from sparse coding)", f"{OUT}/learned_filters.png"
    )

    plt.figure(figsize=(6, 4))
    plt.plot(history["recon"], label="reconstruction loss")
    plt.plot(history["sparsity"], label="sparsity (mean |code|)")
    plt.xlabel("training step")
    plt.legend()
    plt.title("Sparse coding training curves")
    plt.tight_layout()
    plt.savefig(f"{OUT}/training_curves.png", dpi=120)
    plt.close()

    print("=== 3. Measuring orientation tuning curves ===")
    ori_g, resp_g = orientation_tuning_curve(gabor, KERNEL_SIZE, spatial_freq=0.1)
    ori_l, resp_l = orientation_tuning_curve(learned, KERNEL_SIZE, spatial_freq=0.1)
    osi_g = orientation_selectivity_index(resp_g)
    osi_l = orientation_selectivity_index(resp_l)

    print(f"Gabor   OSI: mean={osi_g.mean():.3f}  range=[{osi_g.min():.3f}, {osi_g.max():.3f}]")
    print(f"Learned OSI: mean={osi_l.mean():.3f}  range=[{osi_l.min():.3f}, {osi_l.max():.3f}]")

    np.savez(
        f"{OUT}/tuning_data.npz",
        ori_g=ori_g, resp_g=resp_g, ori_l=ori_l, resp_l=resp_l, osi_g=osi_g, osi_l=osi_l,
    )

    print("=== 4. Simple vs. complex cell classification (F1/F0) ===")
    pref_g = preferred_orientations(ori_g, resp_g)
    pref_l = preferred_orientations(ori_l, resp_l)

    _, simple_resp_g = measure_phase_response(gabor, KERNEL_SIZE, pref_g, spatial_freq=0.1, use_energy=False)
    _, simple_resp_l = measure_phase_response(learned, KERNEL_SIZE, pref_l, spatial_freq=0.1, use_energy=False)
    ph, energy_resp_g = measure_phase_response(gabor, KERNEL_SIZE, pref_g, spatial_freq=0.1, use_energy=True)
    _, energy_resp_l = measure_phase_response(learned, KERNEL_SIZE, pref_l, spatial_freq=0.1, use_energy=True)

    f1f0_simple_g = f1_f0_modulation_ratio(simple_resp_g)
    f1f0_simple_l = f1_f0_modulation_ratio(simple_resp_l)
    f1f0_energy_g = f1_f0_modulation_ratio(energy_resp_g)
    f1f0_energy_l = f1_f0_modulation_ratio(energy_resp_l)

    print(f"Gabor   simple-mode F1/F0: mean={f1f0_simple_g.mean():.3f}  (>1 = simple-cell-like)")
    print(f"Gabor   energy-mode F1/F0: mean={f1f0_energy_g.mean():.3f}  (<1 = complex-cell-like)")
    print(f"Learned simple-mode F1/F0: mean={f1f0_simple_l.mean():.3f}")
    print(f"Learned energy-mode F1/F0: mean={f1f0_energy_l.mean():.3f}")

    np.savez(
        f"{OUT}/f1f0_data.npz",
        ph=ph,
        simple_resp_g=simple_resp_g, energy_resp_g=energy_resp_g,
        simple_resp_l=simple_resp_l, energy_resp_l=energy_resp_l,
        f1f0_simple_g=f1f0_simple_g, f1f0_energy_g=f1f0_energy_g,
        f1f0_simple_l=f1f0_simple_l, f1f0_energy_l=f1f0_energy_l,
    )

    print(f"\nAll figures and data saved to {OUT}/")
    print("Done.")


if __name__ == "__main__":
    main()
