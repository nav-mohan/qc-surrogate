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

Two ways to the same loss: strain_loss calculates everything from the strains; make_rows + rows_loss first calculate, once,
all that depends on the strains only, and are several times faster when a strain is used more than once.
"""
import numpy as np
import torch

from ..cbexact import energy_stress
from .cb_mlp import cubic_invariants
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


def six(X):
    """symmetric (m, 3, 3) -> (m, 6) with the same norm: shears times sqrt 2"""
    r = 2 ** 0.5
    return torch.stack([X[:, 0, 0], X[:, 1, 1], X[:, 2, 2], r * X[:, 1, 2], r * X[:, 0, 2], r * X[:, 0, 1]], 1)


def make_rows(model, E, W, S, e0=0.005, chunk=100000):
    """
    One row of numbers per strain, for rows_loss. They stay valid while the model trains, but not for another S0, C or e0.

    harmonic+sym: W_mlp = harm(E) + scale n2 (g(x) - g(0)), with x the 10 invariants of e = E / strain_scale, n2 = |e|^2 and
    g the network. Only g and scale belong to the model's training. With t = |E| + e0, the 84 numbers are
        x (10) | n2/t dx/dE (10 x 6) | dn2/dE / t (6) | (S - dharm/dE) / t (6) | n2 / t^2 | (W - harm) / t^2
    in the precision of the network. Other forms: E, W, S themselves (19 numbers, float64), nothing gained.
    """
    if model.form != "harmonic+sym":
        return torch.cat([E.flatten(1), W[:, None], S.flatten(1)], 1)
    rows, scale, S0, C = [], model.strain_scale, model.S0.double(), model.C.double()
    for i in range(0, len(E), chunk):
        Ei, Wi, Si = E[i:i + chunk], W[i:i + chunk], S[i:i + chunk]
        e = (Ei / scale).requires_grad_(True)
        x = cubic_invariants(e)
        dx = []
        for k in range(10):
            d = torch.autograd.grad(x[:, k].sum(), e, retain_graph=True)[0]
            dx.append(six(0.5 * (d + d.transpose(1, 2))) / scale)
        e, x = e.detach(), x.detach()
        CE = torch.einsum("ijkl,bkl->bij", C, Ei)
        harm = torch.einsum("ij,bij->b", S0, Ei) + 0.5 * (Ei * CE).sum((1, 2))
        n2, t = (e * e).sum((1, 2)), torch.linalg.matrix_norm(Ei) + e0
        rows.append(torch.cat([x, (torch.stack(dx, 1) * (n2 / t)[:, None, None]).flatten(1), six(2 * e / scale) / t[:, None],
                               six(Si - S0 - CE) / t[:, None], (n2 / t ** 2)[:, None], ((Wi - harm) / t ** 2)[:, None]],
                              1).to(model.net.net[0].weight.dtype))
    return torch.cat(rows)


def rows_loss(model, rows, p_e, p_s, e0=0.005):
    """strain_loss (m,) of the strains behind these rows of make_rows (same e0), differentiable in the model's weights"""
    if model.form != "harmonic+sym":
        return strain_loss(model, rows[:, :9].view(-1, 3, 3), rows[:, 9], rows[:, 10:].view(-1, 3, 3), p_e, p_s, e0)
    x = torch.cat([rows[:, :10], rows.new_zeros(1, 10)]).requires_grad_(True)            # last row: zero strain
    # the bias of the last layer cancels in g(x) - g(0): leave it out, with a gradient of exactly 0. As the difference of two
    # sums its gradient would be rounding noise, which Adam and SOAP would blow up to steps of normal size
    *hidden, last = model.net.net
    h = x
    for layer in hidden:
        h = layer(h)
    dg = torch.autograd.grad((h @ last.weight[0]).sum(), x, create_graph=True)[0][:-1]
    g = (h[:-1] - h[-1]) @ last.weight[0] + 0 * last.bias
    dS = model.scale * (g[:, None] * rows[:, 70:76] + torch.bmm(dg[:, None], rows[:, 10:70].view(-1, 10, 6))[:, 0]) - rows[:, 76:82]
    dW = model.scale * rows[:, 82] * g - rows[:, 83]
    return p_e * dW ** 2 + p_s * (dS ** 2).sum(1)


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
