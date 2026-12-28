"""Stage 1: the training loss, each strain's error for the sampler, and the validation score.

Loss of one strain (eV/atom squared), relative to its size |E| (Frobenius) with the floor e0:
    p_e ((W_mlp - W) / (|E| + e0)^2)^2  +  p_s |S_mlp - S|^2 / (|E| + e0)^2
The prefactors follow the learning rate as in DeePMD-kit, p = p_start x + p_limit (1 - x) with x = lr / lr_start:
stress first (p_s / p_e = 50,000), both equal at the end.

Score of a model: the sum of the relative stress errors, rms |dS| / rms |S|, on three fixed sets of strains:
    common      validation bank, drawn in QC3D's natural mix (probability 1 / q)
    tail        validation bank, |E| > 0.15
    generated   random directions, |E| uniform in [0, emax], as in training but with a seed of their own
It depends on neither e0 nor the prefactors, nor on any other model. Lower is better; 0 is exact.
"""
import numpy as np
import torch

from ..cbexact import energy_stress
from .sampler import generate

SETS = ("common", "tail", "generated")


def prefactors(x, start=(0.02, 1000.0), limit=(1.0, 1.0)):
    """(p_e, p_s) at x = lr / lr_start; start, limit: their values for x = 1 and x = 0"""
    return tuple(a * x + b * (1 - x) for a, b in zip(start, limit))


def strain_loss(model, E, W, S, p_e, p_s, e0=0.005):
    """loss (m,) of every strain E (m, 3, 3), differentiable in the model's weights"""
    E = E.detach().requires_grad_(True)
    Wm = model.energy(E).double()
    Sm = torch.autograd.grad(Wm.sum(), E, create_graph=True)[0]
    Sm = 0.5 * (Sm + Sm.transpose(1, 2))
    s = torch.linalg.matrix_norm(E.detach()) + e0
    return p_e * ((Wm - W) / s ** 2) ** 2 + p_s * ((Sm - S) ** 2).sum((1, 2)) / s ** 2


def strain_errors(model, E, W, S, p_e, p_s, e0=0.005):
    """the same values without gradients, in chunks: the sampler's score"""
    Wm, Sm = energy_stress(model.energy, E)
    s = torch.linalg.matrix_norm(E) + e0
    return p_e * ((Wm - W) / s ** 2) ** 2 + p_s * ((Sm - S) ** 2).sum((1, 2)) / s ** 2


def validation_sets(cbx, bank, n=200000, tail=0.15, emax=0.30, detF=(0.6, 1.5), seed=12345):
    """{name: (E, W, S)}, the same for every run whatever its training seed; bank: strain_bank_val.npz"""
    dev, rng = cbx.R.device, np.random.default_rng(seed)
    with np.load(bank) as z:
        c, q = z["E"], z["q"].astype(np.float64)
    p = np.cumsum(1 / q)
    common = np.minimum(np.searchsorted(p, rng.random(n) * p[-1], side="right"), len(c) - 1)
    large = np.flatnonzero((c[:, :3] ** 2).sum(1) + 2 * (c[:, 3:] ** 2).sum(1) > tail ** 2)
    if len(large) < 100:
        raise ValueError(f"{bank}: only {len(large)} strains with |E| > {tail}")
    if len(large) > n:
        large = rng.choice(large, n, replace=False)
    out = {k: torch.from_numpy(c[i]).to(dev).double()[:, [0, 5, 4, 5, 1, 3, 4, 3, 2]].view(-1, 3, 3)
           for k, i in (("common", common), ("tail", large))}
    out["generated"] = generate(n, emax, detF, torch.Generator(device=dev).manual_seed(seed))
    if not all(bool(cbx.covered(E).all()) for E in out.values()):
        raise ValueError("a strain reaches beyond cbexact's neighbour list: raise its margin")
    return {k: (E, *energy_stress(cbx.W, E)) for k, E in out.items()}


def validate(model, sets):
    """{"score", and per set "S_<set>", "W_<set>": relative stress / energy errors (rms error / rms value)}"""
    out = {}
    for k in SETS:
        E, W, S = sets[k]
        Wm, Sm = energy_stress(model.energy, E)
        out[f"S_{k}"] = float((((Sm - S) ** 2).sum() / (S ** 2).sum()).sqrt())
        out[f"W_{k}"] = float((((Wm - W) ** 2).sum() / (W ** 2).sum()).sqrt())
    return {"score": sum(out[f"S_{k}"] for k in SETS), **out}
