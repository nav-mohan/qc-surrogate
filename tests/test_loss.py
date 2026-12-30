"""qcsurrogate.stage1.loss tests (synthetic potential and bank, no data needed).

    python -m pytest tests/test_loss.py
"""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qcsurrogate import cbexact as cx  # noqa: E402
from qcsurrogate.stage1.cb_mlp import CBLocalMLP  # noqa: E402
from qcsurrogate.stage1 import loss as ls, sampler as sm  # noqa: E402
from test_cbexact import write_setfl  # noqa: E402


@pytest.fixture
def setup(tmp_path):
    """exact energies, a bank: 3000 small strains with q = 0.1, 1000 large ones with q = 1"""
    pot, bank = str(tmp_path / "syn.eam.alloy"), str(tmp_path / "bank.npz")
    write_setfl(pot)
    g = torch.Generator().manual_seed(5)
    E = sm.random_directions(4000, g) * torch.cat([0.03 * torch.rand(3000, 1, 1, generator=g), 0.16 + 0.04 * torch.rand(1000, 1, 1, generator=g)])
    c = E[:, [0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]].numpy().astype(np.float32)
    np.savez(bank, E=c, q=np.repeat([0.1, 1.0], [3000, 1000]).astype(np.float32))
    return cx.CBExact(cx.EAM(pot), margin=1.6), bank


def make_model(cbx, hidden=32):
    torch.manual_seed(0)
    cb = CBLocalMLP(hidden, scale=0.01)
    cb.set_elastic(*cbx.elastic())
    return cb


def test_prefactors():
    assert ls.prefactors(1.0) == (0.02, 1000.0) and ls.prefactors(0.0) == (1.0, 1.0)
    e, s = ls.prefactors(5e-8 / 1e-3)                                                     # the last step of 1e-3 -> 5e-8
    assert abs(s / e - 1.05) < 1e-3


def test_loss(setup):
    cbx, _ = setup
    cb = make_model(cbx)
    E = sm.generate(50, 0.2, (0.6, 1.5), torch.Generator().manual_seed(1))
    W, S = cx.energy_stress(cbx.W, E)
    Wm, Sm = cx.energy_stress(cb.energy, E)
    L = ls.strain_loss(cb, E, W, S, 0.3, 7.0, e0=0.01).detach()
    for k in range(50):
        s = float(torch.linalg.matrix_norm(E[k])) + 0.01
        ref = 0.3 * (float(Wm[k] - W[k]) / s ** 2) ** 2 + 7.0 * float(((Sm[k] - S[k]) ** 2).sum()) / s ** 2
        assert abs(float(L[k]) / ref - 1) < 1e-5
    assert torch.allclose(ls.strain_errors(cb, E, W, S, 0.3, 7.0, e0=0.01), L, rtol=1e-5)
    # gradient in the weights, against a finite difference
    cb = cb.double()
    p, h = cb.net.net[0].weight, 1e-5
    g = torch.autograd.grad(ls.strain_loss(cb, E, W, S, 0.3, 7.0).mean(), p)[0][3, 2]
    v = []
    for d in (h, -2 * h):
        with torch.no_grad():
            p[3, 2] += d
        v.append(float(ls.strain_loss(cb, E, W, S, 0.3, 7.0).mean().detach()))
    assert abs((v[0] - v[1]) / (2 * h) / float(g) - 1) < 1e-4


def test_validation(setup):
    cbx, bank = setup
    sets = ls.validation_sets(cbx, bank, n=2000)
    n = {k: torch.linalg.matrix_norm(v[0]) for k, v in sets.items()}
    assert len(n["tail"]) == 1000 and n["tail"].min() > 0.15 and len(n["common"]) == len(n["generated"]) == 2000
    assert abs(float((n["common"] > 0.15).double().mean()) - 1000 / 31000) < 0.02         # natural mix, not the bank's
    again = ls.validation_sets(cbx, bank, n=2000)
    assert all(torch.equal(sets[k][0], again[k][0]) for k in ls.SETS)
    assert ls.validate(SimpleNamespace(energy=cbx.W), sets)["score"] == 0                 # the exact energy
    r = ls.validate(SimpleNamespace(energy=lambda E: 1.01 * cbx.W(E)), sets)              # 1 % off everywhere
    assert abs(r["score"] - 0.03) < 1e-9 and abs(r["W_tail"] - 0.01) < 1e-9


def test_training(setup):
    """sampler, loss and schedule together: 600 steps of a small model bring the score well down"""
    cbx, bank = setup
    cb, sets = make_model(cbx), ls.validation_sets(cbx, bank, n=2000)
    s = sm.Sampler(cbx, bank, pool=5000, seed=0)
    steps, lr0, lr1 = 600, 3e-3, 1e-4
    opt = torch.optim.AdamW(cb.parameters(), lr=lr0, betas=(0.9, 0.999), weight_decay=0.001)
    first = ls.validate(cb, sets)["score"]
    for k in range(steps):
        x = (lr1 / lr0) ** (k / steps)
        opt.param_groups[0]["lr"] = lr0 * x
        p = ls.prefactors(x)
        if k % 50 == 0:
            s.refresh(None if k < 100 else lambda E, W, S: ls.strain_errors(cb, E, W, S, *p))
        opt.zero_grad()
        ls.strain_loss(cb, *s.batch(256), *p).mean().backward()
        opt.step()
    last = ls.validate(cb, sets)
    print({k: f"{v:.2e}" for k, v in last.items()}, f"first {first:.2e}")
    assert last["score"] < 0.5 * first
