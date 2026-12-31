"""qcsurrogate.stage1.optimizer tests (no data needed).

    python -m pytest tests/test_optimizer.py
"""
import copy
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qcsurrogate.stage1 import train as tr  # noqa: E402
from qcsurrogate.stage1.optimizer import BFGS, SOAP, make_optimizer  # noqa: E402
from test_train import SMALL, repo  # noqa: E402, F401

SOAP_CFG = dict(optimizer="soap", lr=3e-3, beta1=0.95, beta2=0.95)


def test_adamw_unchanged():
    """the default settings are the AdamW that was hard-coded before"""
    p = [torch.nn.Parameter(torch.zeros(2))]
    a, b = make_optimizer(p, tr.CONFIG), torch.optim.AdamW(p, lr=1e-3, betas=(0.9, 0.999), weight_decay=0.001)
    assert type(a) is torch.optim.AdamW and a.defaults == b.defaults
    with pytest.raises(ValueError):
        make_optimizer(p, {**tr.CONFIG, "optimizer": "sgd"})


def test_soap_is_adam_without_rotation():
    """with the axes held at the weights' own (identity), SOAP takes Adam's steps"""
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.randn(6, 4, dtype=torch.float64))
    v = copy.deepcopy(w)
    s, a = SOAP([w], 1e-2, (0.9, 0.99), 0.01, precond_every=10 ** 9), torch.optim.AdamW([v], 1e-2, (0.9, 0.99), weight_decay=0.01)
    w.grad = torch.randn_like(w)
    s.step()                                                                              # sets up; no step
    assert torch.equal(w, v)
    s.state[w]["QA"], s.state[w]["QB"] = torch.eye(6, dtype=torch.float64), torch.eye(4, dtype=torch.float64)
    for _ in range(20):
        w.grad = v.grad = torch.randn_like(w)
        s.step()
        a.step()
    assert torch.allclose(w, v, atol=1e-12)


def test_soap_narrow_valley():
    """a quadratic valley 1e4 times longer than wide, not along the weight axes: SOAP gets much lower than Adam"""
    torch.manual_seed(0)
    q = lambda n: torch.linalg.qr(torch.randn(n, n, dtype=torch.float64))[0]
    L, R, target = q(20) * torch.logspace(0, -1, 20).double(), q(10) * torch.logspace(0, -1, 10).double(), torch.randn(20, 10).double()
    loss, opts = {}, {"adam": lambda p: torch.optim.AdamW(p, 1e-2, weight_decay=0), "soap": lambda p: SOAP(p, 1e-2, weight_decay=0)}
    for name, make in opts.items():
        w = torch.nn.Parameter(torch.zeros(20, 10, dtype=torch.float64))
        opt = make([w])
        for k in range(1500):
            opt.param_groups[0]["lr"] = 1e-2 * (1 - k / 1500)
            opt.zero_grad()
            f = ((L.T @ (w - target) @ R) ** 2).sum()
            f.backward()
            opt.step()
        loss[name] = float(f.detach())
        if name == "soap":
            Q = opt.state[w]["QA"]
            assert torch.allclose(Q.T @ Q, torch.eye(20, dtype=torch.float64), atol=1e-10)
    print(loss)
    assert loss["soap"] < 0.1 * loss["adam"]


def test_bfgs():
    """Rosenbrock's curved valley in 10-D: BFGS reaches the minimum; then it stalls and stops asking for evaluations"""
    p = [torch.nn.Parameter(torch.full((2, 3), -1.0, dtype=torch.float64)), torch.nn.Parameter(torch.full((4,), 1.2, dtype=torch.float64))]
    opt, n = BFGS(p), [0]

    def closure():
        n[0] += 1
        opt.zero_grad()
        x = torch.cat([q.reshape(-1) for q in p])
        f = (100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2).sum()
        f.backward()
        return f.detach()
    for _ in range(30):
        opt.step(closure)
    assert max(float((q - 1).abs().max()) for q in p) < 1e-6 and n[0] < 400
    H = opt.state[p[0]]["H"]
    assert torch.allclose(H, H.T, rtol=1e-6)
    before = n[0]
    opt.state[p[0]]["stalled"] = True
    opt.step(closure)
    assert n[0] == before


def test_train_with_soap(repo):  # noqa: F811
    """soap in the real loop: it learns; interrupted and resumed, the same to the last bit"""
    cfg = {**SMALL, **SOAP_CFG}
    score = tr.train(str(repo / "s"), cfg, "cpu")
    assert 0 < score < 3                                                                  # a new model: about 3
    tr.train(str(repo / "r"), cfg, "cpu", stop_at=350)
    assert tr.train(str(repo / "r"), {}, "cpu") == score


def test_resume_run_from_before(repo):  # noqa: F811
    """a run started before the optimizer settings existed resumes with the defaults"""
    d = repo / "old"
    tr.train(str(d), SMALL, "cpu", stop_at=350)
    ck = torch.load(d / "stage1_last.pt")
    for k in ("optimizer", "beta1", "beta2", "precond_every", "p_e"):
        del ck["config"][k]
    torch.save(ck, d / "stage1_last.pt")
    with pytest.raises(ValueError):
        tr.train(str(d), SOAP_CFG, "cpu")
    assert tr.train(str(d), dict(optimizer="adamw"), "cpu") > 0
