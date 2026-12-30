"""qcsurrogate.stage1.cb_mlp tests (synthetic EAM file from test_cbexact; no data needed).

    python -m pytest tests/test_cb_mlp.py
    python tests/test_cb_mlp.py OLD_CODE_DIR        same weights in the old ef_model.CBLocalMLP: identical energies
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qcsurrogate import cbexact as cx  # noqa: E402
from qcsurrogate.stage1.cb_mlp import FORMS, CBLocalMLP, cube_ops  # noqa: E402
from test_cbexact import random_strains, write_setfl  # noqa: E402


def model(form, tmp, seed=0, depth=2):
    torch.manual_seed(seed)
    m = CBLocalMLP(hidden=32, form=form, mu=0.01, scale=0.002, depth=depth)
    p = os.path.join(tmp, "syn.eam.alloy")
    if not os.path.exists(p):
        write_setfl(p)
    m.set_elastic(*cx.CBExact(cx.EAM(p)).elastic())
    return m.double()


@pytest.mark.parametrize("form,depth", [("harmonic", 2), ("harmonic+sym", 2), ("harmonic+sym", 4)])
def test_harmonic_limit(form, depth, tmp_path):
    """W(0) = 0, dW/dE(0) = S0, d2W/dE2(0) = C exactly, whatever the MLP weights and depth"""
    m = model(form, str(tmp_path), depth=depth)
    assert sum(isinstance(l, torch.nn.Linear) for l in m.net.net) == depth + 1

    def W(e9):
        E = e9.view(1, 3, 3)
        return m.energy(0.5 * (E + E.transpose(1, 2)))[0]
    z = torch.zeros(9, dtype=torch.float64)
    assert abs(float(W(z))) < 1e-15
    assert torch.allclose(torch.autograd.functional.jacobian(W, z).view(3, 3), m.S0, atol=1e-12)
    assert torch.allclose(torch.autograd.functional.hessian(W, z).view(3, 3, 3, 3), m.C, atol=1e-10)


def test_symmetry(tmp_path):
    """harmonic+sym is invariant under the 48 cube operations; harmonic (Voigt inputs) is not"""
    E = random_strains(50, 0.05)
    for form, invariant in (("harmonic+sym", True), ("harmonic", False)):
        m = model(form, str(tmp_path))
        W0 = m.energy(E)
        dev = max(float((m.energy(P @ E @ P.T) - W0).abs().max()) for P in cube_ops())
        assert (dev < 1e-14) == invariant, (form, dev)


@pytest.mark.parametrize("form", FORMS)
def test_node_energies(form, tmp_path):
    """sum of node energies = sum_e (sum of its weights) W(E_e); forces -dE/dx match finite differences"""
    m = model(form, str(tmp_path))
    g = torch.Generator().manual_seed(1)
    x = torch.rand(8, 3, dtype=torch.float64, generator=g) * 4
    T = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4], [4, 5, 6, 7], [2, 3, 6, 7]])
    Dinv = torch.linalg.inv((x[T][:, 1:] - x[T][:, :1]).transpose(1, 2))      # reference = x: zero strain
    xd = x + 0.03 * torch.randn(8, 3, dtype=torch.float64, generator=g)        # deformed
    tw = torch.rand(4, 4, dtype=torch.float64, generator=g)
    En = m.node_energies(xd, T, Dinv, tw)
    W = m.energy(cx.element_strain(xd, T, Dinv))
    assert torch.allclose(En.sum(), (tw.sum(1) * W).sum())
    xr = xd.clone().requires_grad_(True)
    F = -torch.autograd.grad(m.node_energies(xr, T, Dinv, tw).sum(), xr)[0]
    h, d = 1e-6, torch.zeros_like(xd)
    d[5, 1] = h
    fd = -(m.node_energies(xd + d, T, Dinv, tw).sum() - m.node_energies(xd - d, T, Dinv, tw).sum()) / (2 * h)
    assert abs(float(fd - F[5, 1])) < 1e-8


def compare_with_old(old_dir, tmp="/tmp"):
    """the same weights in the old ef_model.CBLocalMLP and the new one give the same energies, every form"""
    sys.path.insert(0, old_dir)
    import ef_model
    E = torch.cat([random_strains(1000, 0.03), random_strains(1000, 0.1, 1)])
    for form in FORMS:
        new = model(form, tmp)
        new.net.float()                                    # MLP in float32 as trained; S0, C stay float64
        old = ef_model.CBLocalMLP(32, 0.01, 0.002, form=form)
        old.load_state_dict(new.state_dict())
        old.net.float()
        with torch.no_grad():
            d = float((new.energy(E) - old.energy(E)).abs().max())
        print(f"{form:13s}: max |W new - old| {d:.1e} eV/atom")
        assert d == 0


if __name__ == "__main__":
    compare_with_old(sys.argv[1])