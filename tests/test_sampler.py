"""qcsurrogate.stage1.sampler tests (synthetic potential and bank, no data needed).

    python -m pytest tests/test_sampler.py
"""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qcsurrogate import cbexact as cx  # noqa: E402
from qcsurrogate.stage1 import sampler as sm  # noqa: E402
from test_cbexact import write_setfl  # noqa: E402


def norm(E):
    return torch.linalg.matrix_norm(E)


@pytest.fixture
def setup(tmp_path):
    pot, bank = str(tmp_path / "syn.eam.alloy"), str(tmp_path / "bank.npz")
    write_setfl(pot)
    c = np.random.default_rng(0).normal(0, 0.01, (5000, 6)).astype(np.float32)
    np.savez(bank, E=c)
    return cx.CBExact(cx.EAM(pot), margin=1.6), bank, c


def test_generate():
    g = torch.Generator().manual_seed(0)
    D = sm.random_directions(200000, g)
    assert torch.allclose(norm(D), torch.ones(1, dtype=torch.float64)) and torch.equal(D, D.transpose(1, 2))
    v = torch.stack([D[:, 0, 0], D[:, 1, 1], D[:, 2, 2], *(2 ** 0.5 * D[:, i, j] for i, j in ((1, 2), (0, 2), (0, 1)))], 1)
    assert torch.allclose(v.T @ v / len(v), torch.eye(6, dtype=torch.float64) / 6, atol=2e-3)     # no preferred direction
    E = sm.generate(100000, 0.3, (0.6, 1.5), g)
    J = torch.sqrt(torch.linalg.det(2 * E + torch.eye(3, dtype=torch.float64)))
    assert len(E) == 100000 and J.min() > 0.6 and J.max() < 1.5 and norm(E).max() <= 0.3
    h = torch.histc(norm(E), 6, 0, 0.3) / len(E)
    assert h.min() > 0.12 and h.max() < 0.2                                               # |E| nearly uniform


def test_pool_and_batches(setup):
    cbx, bank, c = setup
    s = sm.Sampler(cbx, bank, gen_share=0.25, pool=4000, seed=1)
    assert s.refresh() == {}
    real = {tuple(v) for v in c}
    comp = s.E[:, [0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]].float().numpy()
    assert all(tuple(v) in real for v in comp[:3000]) and not any(tuple(v) in real for v in comp[3000:])
    W, S = cx.energy_stress(cbx.W, s.E)
    assert torch.equal(W, s.W) and torch.equal(S, s.S)
    s.drawn[:] = 0
    for _ in range(100):
        E, W, S = s.batch(400)
        assert E.shape == (400, 3, 3) and W.shape == (400,) and S.shape == (400, 3, 3)
    assert s.drawn[:3000].sum() == 30000 and s.drawn[3000:].sum() == 10000                # exact shares
    assert abs(float(s.drawn[:3000].double().var() / 10) - 1) < 0.15                      # even draws: Poisson


def test_weights(setup):
    cbx, bank, _ = setup
    s = sm.Sampler(cbx, bank, gen_share=0.5, pool=2000, c=0.5, seed=1)

    def score(E, W, S):
        return norm(E) ** 2
    info = s.refresh(score)
    for _ in range(400):
        s.batch(5000)
    for a, b in ((0, 1000), (1000, 2000)):                                                # each part on its own
        w = norm(s.E[a:b]) ** 2
        p = w / w.mean() + 0.5
        z = (s.drawn[a:b] - 1e6 * p / p.sum()) / (1e6 * p / p.sum()) ** 0.5
        assert abs(float(z.std()) - 1) < 0.1
    assert info["generated_score"] > 10 * info["bank_score"] and 0.01 < info["generated_top_share"] < 0.1
    most = int(s.drawn.max())
    info = s.refresh(lambda E, W, S: 0.5 * score(E, W, S))
    assert info["max_repeats"] == most and abs(info["top_fixed"] - 0.5) < 1e-9
    s.refresh(lambda E, W, S: torch.zeros(len(E)))                                        # a perfect model: even draws
    assert torch.isfinite(s.batch(100)[1]).all()
    with pytest.raises(ValueError):
        s.refresh(lambda E, W, S: torch.full((len(E),), float("nan")))


def test_no_bank_and_seed(setup, tmp_path):
    cbx, bank, _ = setup
    s, t, o = (sm.Sampler(cbx, gen_share=1.0, pool=500, seed=k) for k in (3, 3, 4))
    for q in (s, t, o):
        q.refresh()
    assert torch.equal(s.batch(50)[0], t.batch(50)[0]) and not torch.equal(s.E, o.E)
    with pytest.raises(ValueError):
        sm.Sampler(cbx, gen_share=0.5)
    b = sm.Sampler(cbx, bank, gen_share=0.0, pool=500)
    b.refresh()
    assert len(b.batch(64)[0]) == 64
    pot = str(tmp_path / "syn.eam.alloy")
    if torch.cuda.is_available():
        g = sm.Sampler(cx.CBExact(cx.EAM(pot, "cuda"), margin=1.6, device="cuda"), bank, pool=500)
        g.refresh(lambda E, W, S: norm(E))
        assert g.batch(64)[0].is_cuda
