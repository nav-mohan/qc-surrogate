"""
Is the loss from stored rows (loss.make_rows + rows_loss) really the same as the current one, also late in training? Changes no file.

    python scripts/check_stored.py runs/stage1/<finished run>/stage1.pt [KEY=VALUE ...]

1. On that trained model: loss of every strain and gradient of the weights, compared with the current code in float64.
   Late in training the errors are small differences of large numbers, so rounding matters most there. "stored" is fine if
   it is no further from the float64 values than "now" is.
2. Short trainings from scratch with both losses (default 10,000 steps, width 256, 3 seeds; same start, same strains).
   Rounding makes the two runs of a seed drift apart, so their scores differ a little; that difference should look like
   chance (either sign) and be no larger than the difference between seeds.
"""
import copy
import math
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from qcsurrogate import cbexact as cx, io  # noqa: E402
from qcsurrogate.diagnostic.cb_random import load_cb  # noqa: E402
from qcsurrogate.stage1 import loss as ls, train as tr  # noqa: E402
from qcsurrogate.stage1.cb_mlp import CBLocalMLP  # noqa: E402
from qcsurrogate.stage1.optimizer import make_optimizer  # noqa: E402
from qcsurrogate.stage1.sampler import Sampler  # noqa: E402


def compare(m, E, W, S, e0):
    """part 1"""
    def values(stored, dtype, p):
        c = copy.deepcopy(m).to(dtype).requires_grad_(True)
        c.S0, c.C = m.S0.double(), m.C.double()
        loss = ls.rows_loss(c, ls.make_rows(c, E, W, S, e0), *p, e0) if stored else ls.strain_loss(c, E, W, S, *p, e0)
        grad = torch.autograd.grad(loss.mean(), list(c.net.parameters()))
        return loss.detach().double(), torch.cat([g.flatten() for g in grad]).double()

    for p in ((0.5, 500.0), (1.0, 1.0)):
        true_loss, true_grad = values(False, torch.float64, p)
        print(f"\n  prefactors p_e {p[0]:g}, p_s {p[1]:g}        gradient   loss, all strains   loss, worst single strain")
        for name, stored, dtype in (("stored, float64", True, torch.float64), ("now, float32", False, torch.float32), ("stored, float32", True, torch.float32)):
            loss, grad = values(stored, dtype, p)
            d = (loss - true_loss).abs()
            print(f"    {name:18s}          {float((grad - true_grad).norm() / true_grad.norm()):10.1e} {float(d.sum() / true_loss.sum()):15.1e}"
                  f" {float(d.max() / true_loss.mean()):20.1e}")


def train(cfg, cbx, bank, sets, stored, dev):
    """part 2: the loop of train.py, without files; returns the score"""
    s = Sampler(cbx, bank, cfg["gen_share"], cfg["pool"], cfg["emax"], c=cfg["c"], seed=cfg["seed"])
    torch.manual_seed(cfg["seed"])
    m = CBLocalMLP(cfg["hidden"], cfg["form"], depth=cfg["depth"]).to(dev)
    m.set_elastic(*cbx.elastic())
    opt, e0 = make_optimizer(m.parameters(), cfg), cfg["e0"]
    for step in range(cfg["steps"]):
        x = 0.5 * (1 + math.cos(math.pi * step / cfg["steps"]))
        p = ls.prefactors(x, start=(cfg["p_e"], cfg["p_e"] * cfg["p_ratio"]))
        if step % cfg["refresh"] == 0:
            s.refresh((lambda E, W, S: ls.strain_errors(m, E, W, S, *p, e0)) if step >= cfg["warmup"] * cfg["steps"] else None)
            if step == 0:
                m.scale.fill_(tr.output_scale(m, s.E, s.W))
            rows = ls.make_rows(m, s.E, s.W, s.S, e0) if stored else None
        opt.param_groups[0]["lr"] = cfg["lr"] * x
        opt.zero_grad(set_to_none=True)
        loss = ls.rows_loss(m, rows[s.draw(cfg["batch"])], *p, e0) if stored else ls.strain_loss(m, *s.batch(cfg["batch"]), *p, e0)
        loss.mean().backward()
        opt.step()
    return ls.validate(m, sets)["score"]


if __name__ == "__main__":
    if len(sys.argv) < 2 or "=" in sys.argv[1]:
        sys.exit(__doc__)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = {**tr.CONFIG, **dict(optimizer="soap", lr=3e-3, beta1=0.95, beta2=0.95, gen_share=0.25, steps=10000),
           **tr.read_config(None, sys.argv[2:])}
    data = os.path.join(io.REPO, cfg["data"])
    bank = os.path.join(data, "strain_bank_train.npz")
    cbx = cx.CBExact(cx.EAM(os.path.join(io.REPO, cfg["potential"]), dev), margin=1.6, device=dev)
    sets = ls.validation_sets(cbx, os.path.join(data, "strain_bank_val.npz"), cfg["n_val"], emax=cfg["emax"])

    m = load_cb(sys.argv[1], dev)
    if m.form != "harmonic+sym":
        sys.exit("this check only knows form=harmonic+sym")
    print(f"1. trained model {sys.argv[1]}: relative differences from the current code in float64")
    compare(m, *(torch.cat([sets[k][j][:20000] for k in ls.SETS]) for j in range(3)), cfg["e0"])

    print(f"\n2. trainings of {cfg['steps']:,} steps, width {cfg['hidden']}, depth {cfg['depth']}: score", flush=True)
    for seed in range(3):
        now, new = (train({**cfg, "seed": seed}, cbx, bank, sets, stored, dev) for stored in (False, True))
        print(f"    seed {seed}:  now {now:.5f}   stored {new:.5f}   ({100 * (new / now - 1):+.1f} %)", flush=True)
