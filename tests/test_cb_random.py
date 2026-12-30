"""qcsurrogate.diagnostic.cb_random tests (synthetic potential and strains, no data needed).

    python -m pytest tests/test_cb_random.py
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qcsurrogate import cbexact as cx  # noqa: E402
from qcsurrogate.diagnostic import cb_random as cr  # noqa: E402
from qcsurrogate.stage1.cb_mlp import CBLocalMLP  # noqa: E402
from test_cbexact import write_setfl  # noqa: E402


def test_usable(tmp_path):
    pot = str(tmp_path / "syn.eam.alloy")
    write_setfl(pot)
    cbx = cx.CBExact(cx.EAM(pot))
    E = cr.random_strains(20000, 0.6, 0, "cpu")
    ref = cbx.covered(E)
    assert 0 < int(ref.sum()) < len(E) and torch.equal(cr.usable(cbx, E), ref)


def test_bank(tmp_path, monkeypatch, capsys):
    """the streamed --bank statistics equal a direct calculation on the same strains"""
    pot, d = str(tmp_path / "syn.eam.alloy"), tmp_path / "runs" / "m" / "stage1"
    write_setfl(pot)
    d.mkdir(parents=True)
    cbx = cx.CBExact(cx.EAM(pot))
    torch.manual_seed(0)
    cb = CBLocalMLP(16)
    cb.set_elastic(*cbx.elastic())
    torch.save({"model": {f"cb_mlp.{k}": v for k, v in cb.state_dict().items()}}, d / "stage1.pt")
    rng = np.random.default_rng(0)
    c = (rng.uniform(-1, 1, (3000, 6)) * rng.uniform(0, 0.1, (3000, 1))).astype(np.float32)
    mixed, q = rng.random(3000) < 0.5, np.where(rng.random(3000) < 0.5, 1.0, 0.25).astype(np.float32)
    np.savez(tmp_path / "bank.npz", E=c, q=q, mixed=mixed)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["x", str(d / "stage1.pt"), "--bank", "bank.npz", "--potential", pot, "--device", "cpu"])
    run = cr.run_bank
    monkeypatch.setattr(cr, "run_bank", lambda *a: run(*a, chunk=700))                    # several chunks
    cr.main()
    z = np.load("cb_bank_m_stage1_hist.npz")
    E = torch.zeros(3000, 3, 3, dtype=torch.float64)
    for k, (i, j) in enumerate(cr.IJ):
        E[:, i, j] = E[:, j, i] = torch.tensor(c[:, k]).double()
    (Wx, Sx), (Wm, Sm) = cr.energy_stress(cbx.W, E), cr.energy_stress(cb.energy, E)
    en, dW, dS = (v.numpy() for v in (torch.linalg.matrix_norm(E), Wm - Wx, torch.linalg.matrix_norm(Sm - Sx)))
    ns = len(cr.SHELLS) - 1
    for r in range(2 * ns):
        m = (mixed == (r >= ns)) & (en >= cr.SHELLS[r % ns]) & (en < cr.SHELLS[r % ns + 1])
        assert z["stats"][0, r] == m.sum()
        assert np.allclose(z["stats"][1:4, r], [(1 / q[m]).sum(), (dW[m] ** 2 / q[m]).sum(), (dS[m] ** 2 / q[m]).sum()], rtol=1e-5)
        assert np.isclose(z["worst_dS"][r], dS[m].max() if m.any() else 0, rtol=1e-5)
    assert np.all(z["components"][:, :, 0].sum((-1, -2)) == 3000)
    assert np.allclose(z["components"][:, :, 1].sum((-1, -2)), en.sum())
    assert len(list(tmp_path.glob("cb_bank_m_stage1_*.png"))) == 5
