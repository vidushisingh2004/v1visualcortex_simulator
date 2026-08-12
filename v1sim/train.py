"""
Train LearnedV1 with a sparse-coding objective (Olshausen & Field, 1996
style): reconstruct natural-image patches as a *sparse* linear
combination of learned filters. The key idea, and the whole point of
this experiment: nobody tells the filters to be oriented edge
detectors. That structure emerges purely from (a) natural image
statistics and (b) a sparsity constraint on how many filters can
be "active" at once.

We implement this as a simple sparse autoencoder:
    code = conv(image)                       # encoder = analysis filters
    recon = conv_transpose(code)              # decoder = synthesis filters (tied weights)
    loss = ||image - recon||^2 + lambda * ||code||_1

Tied weights keep the encoder and decoder filters identical, which is
what lets us interpret conv.weight directly as "receptive fields" the
same way we interpret the Gabor bank's weights.
"""

import torch
import torch.nn.functional as F

from v1sim.stimuli import natural_patches
from v1sim.v1_model import LearnedV1


def sparse_coding_loss(image, code, recon, l1_weight):
    recon_loss = F.mse_loss(recon, image)
    sparsity_loss = code.abs().mean()
    return recon_loss + l1_weight * sparsity_loss, recon_loss.item(), sparsity_loss.item()


def train_learned_v1(
    kernel_size=15,
    n_filters=16,
    patch_size=15,
    n_steps=1500,
    batch_size=64,
    lr=1e-2,
    l1_weight=0.05,
    seed=0,
    verbose=True,
    reinit_dead_units=True,
    dead_check_every=200,
    dead_warmup=400,
    dead_threshold=0.15,
):
    """
    Trains a LearnedV1 model via sparse coding on natural-statistics
    patches and returns the trained model plus a loss history dict.

    Dead-unit reinitialization: in sparse coding it's common for a
    fraction of filters to never win the competition for sparse
    activation and get stuck near their random initialization forever
    (a "dead unit"/"dead atom"). Every `dead_check_every` steps (after
    `dead_warmup` steps of burn-in), we compare each filter's
    exponential moving average activation against the population
    median and reinitialize any filter activating at less than
    `dead_threshold` x the median directly from a random data patch --
    a standard dictionary-learning trick (re-seed dead atoms from data)
    that's far more effective than reinitializing to random noise, and
    we also clear that filter's Adam momentum so stale gradients don't
    fight the new direction.
    """
    torch.manual_seed(seed)
    model = LearnedV1(kernel_size=kernel_size, n_filters=n_filters)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {"total": [], "recon": [], "sparsity": [], "n_reinit": []}
    activation_ema = torch.zeros(n_filters)
    ema_decay = 0.98
    total_reinit = 0

    for step in range(n_steps):
        patches = natural_patches(patch_size, batch_size, seed=None)

        # encode/decode with NO padding here (regardless of the layer's
        # own padding setting, which is only relevant later for sliding
        # the filters across full images in analysis.py) so a patch of
        # exactly kernel_size collapses to one code vector per filter
        code = F.conv2d(patches, model.conv.weight, padding=0)  # (B, n_filters, 1, 1)
        recon = F.conv_transpose2d(code, model.conv.weight, padding=0)  # (B, 1, patch_size, patch_size)

        loss, recon_l, sparse_l = sparse_coding_loss(patches, code, recon, l1_weight)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # re-normalize filter energy after each step -- without this,
        # the optimizer can trivially "cheat" sparsity by shrinking
        # filter norms rather than actually using fewer active units
        with torch.no_grad():
            w = model.conv.weight
            norms = w.flatten(1).norm(dim=1).clamp_min(1e-8)
            w.div_(norms.view(-1, 1, 1, 1))

            batch_activation = code.detach().abs().mean(dim=(0, 2, 3))  # (n_filters,)
            activation_ema.mul_(ema_decay).add_(batch_activation, alpha=1 - ema_decay)

        n_reinit_this_step = 0
        if reinit_dead_units and step >= dead_warmup and step % dead_check_every == 0:
            with torch.no_grad():
                median_act = activation_ema.median().clamp_min(1e-8)
                dead_mask = activation_ema < (dead_threshold * median_act)
                dead_idx = torch.nonzero(dead_mask).flatten()

                if len(dead_idx) > 0:
                    fresh_patches = natural_patches(kernel_size, len(dead_idx), seed=None)
                    for j, filt_idx in enumerate(dead_idx):
                        new_dir = fresh_patches[j, 0]
                        new_dir = new_dir - new_dir.mean()
                        norm = new_dir.norm().clamp_min(1e-8)
                        model.conv.weight[filt_idx, 0] = new_dir / norm
                        activation_ema[filt_idx] = median_act  # give it a fair chance before next check

                    # clear stale Adam momentum for the reinitialized filters only
                    state = optimizer.state.get(model.conv.weight, None)
                    if state:
                        for key in ("exp_avg", "exp_avg_sq"):
                            if key in state:
                                state[key][dead_idx] = 0.0

                    n_reinit_this_step = len(dead_idx)
                    total_reinit += n_reinit_this_step

        history["total"].append(loss.item())
        history["recon"].append(recon_l)
        history["sparsity"].append(sparse_l)
        history["n_reinit"].append(n_reinit_this_step)

        if verbose and (step % 300 == 0 or step == n_steps - 1):
            print(
                f"step {step:5d} | total {loss.item():.4f} | "
                f"recon {recon_l:.4f} | sparsity {sparse_l:.4f} | "
                f"reinit_so_far {total_reinit}"
            )

    return model, history


if __name__ == "__main__":
    model, history = train_learned_v1()
    torch.save(model.state_dict(), "outputs/learned_v1.pt")
    print("saved trained model to outputs/learned_v1.pt")
