"""qcsurrogate.cbexact tests.

    python -m pytest tests/test_cbexact.py                       synthetic EAM file (no data needed)
    python tests/test_cbexact.py POTENTIAL OLD_CODE_DIR          the real potential vs the old ef_cbexact / ef_nlgen
"""
import os
import sys

import numpy as np
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from qcsurrogate import cbexact as cx  # noqa: E402

A0, RC = 4.0318, 6.0630634616


def write_setfl(path, nr=3000, nrho=2000):
    """a smooth synthetic single-element setfl file whose rho table ends ~15 % above the bulk value"""
    r = np.linspace(0, RC, nr)
    cut = np.clip(1 - r / RC, 0, None) ** 3
    rho = np.exp(-1.5 * (r - 2.85)) * cut
    rphi = r * 0.3 * (np.exp(-4 * (r - 2.85)) - 2 * np.exp(-2 * (r - 2.85))) * cut
    rho_bulk = 12 * np.interp(A0 / 2 ** 0.5, r, rho) + 6 * np.interp(A0, r, rho)       # rough
    rho_max = 1.15 * rho_bulk
    rr = np.linspace(0, rho_max, nrho)
    F = -np.sqrt(rr) + 0.05 * rr ** 2
    with open(path, "w") as f:
        f.write("synthetic\n\n\n1 Al\n")
        f.write(f"{nrho} {rho_max / (nrho - 1):.16e} {nr} {RC / (nr - 1):.16e} {RC:.16e}\n13 26.98 {A0} fcc\n")
        for t in (F, rho, rphi):
            f.write("\n".join(f"{v:.16e}" for v in t) + "\n")


def random_strains(n, scale, seed=0):
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(n, 3, 3, dtype=torch.float64, generator=g) * scale
    return 0.5 * (A + A.transpose(1, 2))


def lattice(F, cells=8):
    """atoms of a cube of FCC lattice deformed by F, and the index of the atom nearest the centre"""
    g = np.arange(-cells, cells + 1)
    c = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    X = (c[:, None] + np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])).reshape(-1, 3) * A0
    return X @ F.T, int(np.argmin((X ** 2).sum(1)))


def test_physics(tmp_path):
    p = str(tmp_path / "syn.eam.alloy")
    write_setfl(p)
    eam = cx.EAM(p)
    cbx = cx.CBExact(eam, A0)
    I = torch.eye(3, dtype=torch.float64)
    assert abs(float(cbx.W(torch.zeros(1, 3, 3, dtype=torch.float64))[0])) < 1e-12
    # F continuous in value and slope at rho_max (linear extrapolation)
    h = 1e-7
    rr = torch.tensor([eam.rhobar_max - h, eam.rhobar_max, eam.rhobar_max + h], dtype=torch.float64)
    Fv = eam.F(rr)
    assert abs(float((Fv[2] - Fv[1]) - (Fv[1] - Fv[0]))) < 1e-12
    # a homogeneously deformed lattice: the central atom's EAM energy = W, including compression past rho_max
    crossed = False
    for Fm in (I.numpy(), np.diag([1.04, 1, 0.98]), 0.9 * np.eye(3), np.eye(3) + 0.05 * np.outer([1, 0, 0], [0, 1, 0])):
        x, k = lattice(Fm)
        pairs = torch.tensor(cKDTree(x).query_pairs(RC, output_type="ndarray"), dtype=torch.long)
        E, rhobar = cx.eam_energies(eam, torch.tensor(x), pairs, cbx.e_ref)
        Eg = torch.tensor(0.5 * (Fm.T @ Fm - np.eye(3)))[None]
        assert abs(float(E[k] - cbx.W(Eg)[0])) < 1e-10
        crossed |= float(rhobar[k]) > eam.rhobar_max
    assert crossed                                                           # 0.9 compression is past rho_max
    # stress: autograd vs finite differences; elastic constants: cubic symmetry
    E = random_strains(4, 0.03).requires_grad_(True)
    S = torch.autograd.grad(cbx.W(E).sum(), E)[0]
    d = torch.zeros(4, 3, 3, dtype=torch.float64)
    d[:, 0, 1] = d[:, 1, 0] = 1e-6
    fd = (cbx.W(E.detach() + d) - cbx.W(E.detach() - d)) / 2e-6
    assert torch.allclose(fd, S[:, 0, 1] + S[:, 1, 0], atol=1e-8)
    S0, C = cbx.elastic()
    assert abs(float(C[0, 0, 0, 0] - C[1, 1, 1, 1])) < 1e-10 and abs(float(C[0, 0, 1, 1] - C[1, 1, 2, 2])) < 1e-10
    assert float(cbx.covered(-0.25 * I[None])) == 0 and bool(cbx.covered(random_strains(10, 0.05)).all())


def compare_with_old(potential, old_dir):
    """the real potential: new module vs the old ef_cbexact (W, elastic constants) and ef_nlgen (EAM energies)"""
    sys.path.insert(0, old_dir)
    import ef_cbexact as old
    import ef_nlgen
    new_cbx = cx.CBExact(cx.EAM(potential), A0)
    old_cbx = old.CBExact(old.EAM(potential, extrap="linear"), A0)
    E = torch.cat([random_strains(20000, 0.03), random_strains(20000, 0.08, 1), -0.08 * torch.eye(3)[None].double()])
    dW = (new_cbx.W(E) - old_cbx.W(E)).abs().max()
    dC = max((a - b).abs().max() for a, b in zip(new_cbx.elastic(), old_cbx.elastic()))
    lab = ef_nlgen.Labeler(potential)
    x, _ = lattice(np.eye(3) + 0.03 * np.random.default_rng(0).normal(size=(3, 3)), cells=5)
    x = x + np.random.default_rng(1).normal(0, 0.1, x.shape)
    p = lab.pairs(x)
    En = cx.eam_energies(new_cbx.eam, torch.tensor(x), torch.tensor(p, dtype=torch.long), new_cbx.e_ref)[0]
    Eo = lab.energies(torch.tensor(x), torch.tensor(p, dtype=torch.long))[0]
    dE = (En - Eo).abs().max()
    print(f"{potential}: max |W new - old| {float(dW):.1e} eV/atom over {len(E)} strains; elastic constants "
          f"{float(dC):.1e}; EAM energies of {len(x)} atoms {float(dE):.1e} eV (all 0 expected)")
    assert dW == 0 and dC == 0 and dE < 1e-12


if __name__ == "__main__":
    compare_with_old(sys.argv[1], sys.argv[2])
