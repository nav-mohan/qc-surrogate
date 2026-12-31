"""The fast loss (loss.make_rows + rows_loss) against strain_loss, and what else changed with it.

    python -m pytest tests/test_rows.py
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qcsurrogate import cbexact as cx  # noqa: E402
from qcsurrogate.stage1 import loss as ls  # noqa: E402
from qcsurrogate.stage1.cb_mlp import FORMS, CBLocalMLP  # noqa: E402
from qcsurrogate.stage1.sampler import Sampler  # noqa: E402
from test_cbexact import write_setfl  # noqa: E402


@pytest.fixture
def cbx(tmp_path):
    write_setfl(str(tmp_path / "syn.eam.alloy"))
    return cx.CBExact(cx.EAM(str(tmp_path / "syn.eam.alloy")), margin=1.6)


def model(cbx, form="harmonic+sym", **kw):
    torch.manual_seed(1)
    m = CBLocalMLP(16, form, scale=0.3, **kw)
    m.set_elastic(*cbx.elastic())
    return m


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("p", [(0.02, 1000.0), (1.0, 1.0), (1.0, 0.0)])                   # the last: the energy part alone
def test_same_loss_and_gradient(cbx, form, p):
    s = Sampler(cbx, gen_share=1, pool=500, seed=2)
    s.refresh()
    E = torch.cat([s.E, 1e-5 * s.E[:20], 0 * s.E[:1]])                                    # tiny strains and no strain at all, too
    W, S = cx.energy_stress(cbx.W, E)
    m = model(cbx, form, depth=3).double()
    a = ls.strain_loss(m, E, W, S, *p, 0.004)
    b = ls.rows_loss(m, ls.make_rows(m, E, W, S, 0.004, chunk=150), *p, 0.004)
    assert torch.allclose(a, b, rtol=1e-9, atol=1e-12 * float(a.detach().max()))
    u, v = (torch.autograd.grad(x.sum(), list(m.net.parameters())) for x in (a, b))
    size = max(float(g.abs().max()) for g in u)
    assert all(torch.allclose(g, h, rtol=1e-9, atol=1e-12 * size) for g, h in zip(u, v))
    if form == "harmonic+sym":                                                            # the last bias has no effect: not even rounding noise
        assert float(v[-1]) == 0


def test_rows_survive_training(cbx):
    """the rows stay valid when weights and scale change"""
    s = Sampler(cbx, gen_share=1, pool=300, seed=3)
    s.refresh()
    m = model(cbx).double()
    rows = ls.make_rows(m, s.E, s.W, s.S)
    with torch.no_grad():
        for w in m.net.parameters():
            w += 0.1 * torch.randn_like(w)
        m.scale.fill_(0.7)
    assert torch.allclose(ls.rows_loss(m, rows, 1.0, 5.0), ls.strain_loss(m, s.E, s.W, s.S, 1.0, 5.0), rtol=1e-9)


def test_draw(cbx):
    """draw gives the strains of batch, and counts them"""
    a, b = (Sampler(cbx, gen_share=1, pool=300, seed=4) for _ in range(2))
    a.refresh(), b.refresh()
    i = a.draw(1000)
    assert torch.equal(a.E[i], b.batch(1000)[0])
    assert torch.equal(a.drawn, torch.bincount(i, minlength=300)) and torch.equal(a.drawn, b.drawn)


def test_checkpoints_and_elastic_check(cbx):
    m = model(cbx)
    # the names in checkpoints have not changed
    assert [k for k in m.state_dict() if not k.startswith("net.")] == ["form_id", "mu", "scale", "S0", "C"]
    new, E = CBLocalMLP(16), 0.01 * torch.eye(3, dtype=torch.float64)[None]
    with pytest.raises(RuntimeError):                                                     # elastic constants not set
        new.energy(E)
    new.load_state_dict(m.state_dict())
    assert torch.equal(new.energy(E), m.energy(E))
    with pytest.raises(RuntimeError):                                                     # another form
        CBLocalMLP(16, "harmonic").load_state_dict(CBLocalMLP(16, "mlp").state_dict())
