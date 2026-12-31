"""
Where does the time of a stage-1 training step go, and how much would storing the invariants save? Trains nothing that is
kept and changes no other file.

    python scripts/bench_step.py [KEY=VALUE ...]        settings of train.py, e.g. hidden=512 gen_share=1.0

Three versions of the same step (same strains, same loss, same optimizer):
    now         as train.py does it
    no waiting  the same calculation without the places where Python stops to wait for a number from the GPU
                (the checks in CBLocalMLP.energy, bincount in Sampler.batch)
    stored      everything that depends only on the strain is calculated once per pool and looked up (see store)
"""
import copy
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from qcsurrogate import cbexact as cx, io  # noqa: E402
from qcsurrogate.stage1 import loss as ls, train as tr  # noqa: E402
from qcsurrogate.stage1.cb_mlp import CBLocalMLP, cubic_invariants  # noqa: E402
from qcsurrogate.stage1.optimizer import make_optimizer  # noqa: E402
from qcsurrogate.stage1.sampler import Sampler  # noqa: E402

P_E, P_S = 0.5, 500.0                                                                     # loss prefactors half way through a run


# ---------------------------------------------------------------------------------------------- version "stored"
def six(X):
    """symmetric (m, 3, 3) -> (m, 6) with the same norm: shears times sqrt 2"""
    r = 2 ** 0.5
    return torch.stack([X[:, 0, 0], X[:, 1, 1], X[:, 2, 2], r * X[:, 1, 2], r * X[:, 0, 2], r * X[:, 0, 1]], 1)


def store(m, E, W, S, e0, dtype, chunk=100000):
    """
    The model is W = harm(E) + scale n2 (g(x) - g(0)): x = the 10 invariants of e = E / strain_scale, n2 = |e|^2, g = the
    network. Only g changes during training. With t = |E| + e0, one row (84 numbers) per strain:
        x (10) | n2/t dx/dE (10 x 6) | dn2/dE / t (6) | (S - dharm/dE) / t (6) | n2 / t^2 | (W - harm) / t^2
    """
    out, S0, C = [], m.S0.double(), m.C.double()
    for i in range(0, len(E), chunk):
        Ei, Wi, Si = E[i:i + chunk], W[i:i + chunk], S[i:i + chunk]
        e = (Ei / m.strain_scale).requires_grad_(True)
        x = cubic_invariants(e)
        J = []
        for k in range(10):
            d = torch.autograd.grad(x[:, k].sum(), e, retain_graph=True)[0]
            J.append(six(0.5 * (d + d.transpose(1, 2))) / m.strain_scale)
        e, x = e.detach(), x.detach()
        CE = torch.einsum("ijkl,bkl->bij", C, Ei)
        harm = torch.einsum("ij,bij->b", S0, Ei) + 0.5 * (Ei * CE).sum((1, 2))
        n2, t = (e * e).sum((1, 2)), torch.linalg.matrix_norm(Ei) + e0
        out.append(torch.cat([x, (torch.stack(J, 1) * (n2 / t)[:, None, None]).flatten(1), six(2 * e / m.strain_scale) / t[:, None],
                              six(Si - S0 - CE) / t[:, None], (n2 / t ** 2)[:, None], ((Wi - harm) / t ** 2)[:, None]], 1).to(dtype))
    return torch.cat(out)


def stored_loss(m, P, p_e, p_s):
    """loss.strain_loss from the rows P of store()"""
    x = torch.cat([P[:, :10], P.new_zeros(1, 10)]).requires_grad_(True)                   # last row: zero strain
    g = m.net(x)[:, 0]
    dg = torch.autograd.grad(g.sum(), x, create_graph=True)[0][:-1]
    g = g[:-1] - g[-1]
    dS = m.scale * (g[:, None] * P[:, 70:76] + torch.bmm(dg[:, None], P[:, 10:70].view(-1, 10, 6))[:, 0]) - P[:, 76:82]
    dW = m.scale * P[:, 82] * g - P[:, 83]
    return p_e * dW ** 2 + p_s * (dS ** 2).sum(1)


# ---------------------------------------------------------------------------------------------- version "no waiting"
def draw(s, n):
    """Sampler.batch's strain numbers, with the draws counted by index_add_ in place of bincount"""
    i = []
    for (name, a, b), cdf in zip(s.parts, s.cdf):
        k = n if len(s.parts) == 1 else round(n * s.gen_share) if name == "generated" else n - round(n * s.gen_share)
        u = torch.rand(k, dtype=torch.float64, device=s.gen.device, generator=s.gen)
        i.append(a + torch.searchsorted(cdf, u, right=True).clamp(max=b - a - 1))
    i = torch.cat(i)
    s.drawn.index_add_(0, i, torch.ones_like(i))
    return i


class NoWaiting:
    """CBLocalMLP.energy for harmonic+sym, without its checks"""
    def __init__(self, m):
        self.m = m

    def energy(self, E):
        m, dtype = self.m, self.m.net.net[0].weight.dtype
        e = E / m.strain_scale
        harm = torch.einsum("ij,bij->b", m.S0, E) + 0.5 * torch.einsum("bij,ijkl,bkl->b", E, m.C, E)
        g = m.net(cubic_invariants(e).to(dtype))[:, 0] - m.net(cubic_invariants(torch.zeros_like(e[:1])).to(dtype))[0, 0]
        return harm.to(dtype) + m.scale * (e * e).sum((1, 2)).to(dtype) * g


# ---------------------------------------------------------------------------------------------- the test
def main(cfg, dev, warm=50, steps=500):
    def clock():
        if dev == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter()

    def timed(f, repeat=3):
        """best time of f() in ms, after one call that does not count"""
        f()
        times = []
        for _ in range(repeat):
            t = clock()
            f()
            times.append(clock() - t)
        return 1000 * min(times)

    if cfg["form"] != "harmonic+sym":
        raise ValueError("this test only knows form=harmonic+sym")
    print("GPU:", torch.cuda.get_device_name(0) if dev == "cuda" else "none", "  torch", torch.__version__)
    print("  ".join(f"{k}={cfg[k]}" for k in ("hidden", "depth", "gen_share", "pool", "batch", "optimizer")))
    data = os.path.join(io.REPO, cfg["data"])
    cbx = cx.CBExact(cx.EAM(os.path.join(io.REPO, cfg["potential"]), dev), margin=1.6, device=dev)
    s = Sampler(cbx, os.path.join(data, "strain_bank_train.npz") if cfg["gen_share"] < 1 else None, cfg["gen_share"],
                cfg["pool"], cfg["emax"], c=cfg["c"], seed=0)
    s.refresh()
    torch.manual_seed(0)
    m = CBLocalMLP(cfg["hidden"], cfg["form"], depth=cfg["depth"]).to(dev)
    m.set_elastic(*cbx.elastic())
    m.scale.fill_(tr.output_scale(m, s.E, s.W))
    n, e0 = cfg["batch"], cfg["e0"]

    # 1. are the versions the same calculation?
    P = store(m, s.E, s.W, s.S, e0, torch.float32)
    i = draw(s, n)
    print("\nsame result as now? largest difference in the gradient of the weights, relative to its size")
    for dtype in (torch.float64, torch.float32):
        c = copy.deepcopy(m).to(dtype)
        c.S0, c.C = m.S0, m.C                                                             # always float64
        rows = store(m, s.E[i], s.W[i], s.S[i], e0, dtype)
        grads = []
        for loss in (ls.strain_loss(c, s.E[i], s.W[i], s.S[i], P_E, P_S, e0), ls.strain_loss(NoWaiting(c), s.E[i], s.W[i], s.S[i], P_E, P_S, e0),
                     stored_loss(c, rows, P_E, P_S)):
            grads.append(torch.cat([g.flatten() for g in torch.autograd.grad(loss.mean(), list(c.net.parameters()))]).double())
        print(f"    {str(dtype)[6:]}: " + "   ".join(f"{name} {float((g - grads[0]).norm() / grads[0].norm()):.1e}"
                                                    for name, g in zip(("no waiting", "stored"), grads[1:])))

    # 2. one training step
    def now(c):
        return lambda: s.batch(n), lambda b: ls.strain_loss(c, *b, P_E, P_S, e0)

    def no_waiting(c):
        w = NoWaiting(c)
        return lambda: (lambda i: (s.E[i], s.W[i], s.S[i]))(draw(s, n)), lambda b: ls.strain_loss(w, *b, P_E, P_S, e0)

    def stored(c):
        return lambda: P[draw(s, n)], lambda b: stored_loss(c, b, P_E, P_S)

    versions = {"now": now, "no waiting": no_waiting, "stored": stored}
    total = {k: [] for k in versions}
    parts = {k: [0.0] * 4 for k in versions}
    for _ in range(2):                                                                    # twice, in turn: other jobs may share the GPU
        for name, version in versions.items():
            c = copy.deepcopy(m)
            opt = make_optimizer(c.parameters(), cfg)
            get, loss_of = version(c)

            def step(split=False):
                t = [clock()] if split else None
                opt.zero_grad(set_to_none=True)
                b = get()
                if split:
                    t.append(clock())
                loss = loss_of(b).mean()
                if split:
                    t.append(clock())
                loss.backward()
                if split:
                    t.append(clock())
                opt.step()
                if split:
                    t.append(clock())
                    for k in range(4):
                        parts[name][k] += 1000 * (t[k + 1] - t[k]) / (2 * 200)

            for _ in range(warm):
                step()
            t0 = clock()
            for _ in range(steps):
                step()
            total[name].append(1000 * (clock() - t0) / steps)
            for _ in range(200):
                step(split=True)

    # 3. what happens once per pool
    def score_lambda(E, W, S):
        return ls.strain_errors(m, E, W, S, P_E, P_S, e0)

    whole = timed(lambda: s.refresh(score_lambda), 2)
    label = timed(lambda: cx.energy_stress(cbx.W, s.E), 2)
    score = timed(lambda: score_lambda(s.E, s.W, s.S), 2)
    build = timed(lambda: store(m, s.E, s.W, s.S, e0, torch.float32), 2)

    print(f"\none step, ms        {'total':>8s}   {'pick batch':>10s} {'loss':>8s} {'backward':>8s} {'optimizer':>9s}      (the parts are timed separately,")
    for k in versions:
        print(f"    {k:14s}  {sum(total[k]) / 2:8.2f}   {parts[k][0]:10.2f} {parts[k][1]:8.2f} {parts[k][2]:8.2f} {parts[k][3]:9.2f}"
              + ("       so they add up to more)" if k == "now" else ""))
    print(f"\nonce per pool, ms    new pool {whole:.0f}   of which exact labels {label:.0f}, the model's errors {score:.0f}, the rest {whole - label - score:.0f};"
          f"   storing would add {build:.0f}   ({P.numel() * P.element_size() / 2 ** 20:.0f} MB)")
    print("\nper 1M training steps")
    for k in versions:
        ms = sum(total[k]) / 2 + (whole + (build if k == "stored" else 0)) / cfg["refresh"]
        print(f"    {k:14s}  {ms * 1e6 / 3.6e6:6.2f} h")

    # 4. one chunk of BFGS / L-BFGS (float64)
    k = min(50000, cfg["pool"])
    c = copy.deepcopy(m).double()
    rows = store(m, s.E[:k], s.W[:k], s.S[:k], e0, torch.float64)
    a = timed(lambda: ls.strain_loss(c, s.E[:k], s.W[:k], s.S[:k], 1.0, 1.0, e0).sum().backward(), 10)
    b = timed(lambda: stored_loss(c, rows, 1.0, 1.0).sum().backward(), 10)
    print(f"\nBFGS, loss and gradient of {k:,} strains in float64:  now {a:.1f} ms   stored {b:.1f} ms")


if __name__ == "__main__":
    given = tr.read_config(None, sys.argv[1:])
    main({**tr.CONFIG, **dict(optimizer="soap", lr=3e-3, beta1=0.95, beta2=0.95, gen_share=0.25), **given},
         "cuda" if torch.cuda.is_available() else "cpu")
