"""
Stage 1 with L-BFGS or full BFGS (method=bfgs), from scratch or as a polish of a trained model.

    python -m qcsurrogate.stage1.lbfgs RUN_DIR [KEY=VALUE ...]                              from scratch
    python -m qcsurrogate.stage1.lbfgs RUN_DIR init=runs/.../stage1.pt [KEY=VALUE ...]      polish that model

How it differs from train.py: L-BFGS compares gradients of successive steps, so the loss must be the same function all
the time. Hence one fixed set of n_strains strains (one pool of the sampler, bank and generated mixed by gen_share, no
RAD), fixed loss prefactors p_e = p_s = 1 (where train.py's schedule ends), and float64.
Work: one evaluation = loss and gradient on all n_strains = n_strains / 8192 mini-batches of train.py. The default,
1600 evaluations of 1M strains, is about the work of 200,000 training steps.

CONFIG
    - init : the stage1.pt to polish (its form, width, depth are kept); empty = from scratch
    - data, potential, form, hidden, depth, gen_share, emax, e0, n_val, seed : as in train.py (form, hidden, depth: scratch only)
    - n_strains : size of the fixed training set
    - evals : how many evaluations in total
    - method : lbfgs, or bfgs (optimizer.BFGS: remembers all steps, in a matrix of 8 n^2 bytes for n weights)
    - history : how many past steps L-BFGS remembers (bfgs: not used)
    - val_every : validate and save every so many evaluations
    - chunk : strains per forward/backward pass (memory only, no effect on the result)
Writes in RUN_DIR: config.json, log.csv, stage1.pt (updated at every validation: a stopped run can be continued with
init=RUN_DIR/stage1.pt in a new directory). In log.csv "step" is the equivalent number of train.py steps of 8192.
"""
import argparse
import csv
import json
import math
import os
import time

import torch

from .. import cbexact as cx, io
from . import loss as ls
from .cb_mlp import CBLocalMLP
from .optimizer import BFGS
from .sampler import Sampler
from .train import CONFIG as TRAIN_CONFIG, output_scale, read_config, save

SHARED = ("data", "potential", "form", "hidden", "depth", "gen_share", "emax", "e0", "n_val", "seed")
CONFIG = {**{k: TRAIN_CONFIG[k] for k in SHARED}, **dict(init="", method="lbfgs", n_strains=1000000, evals=1600, history=100, val_every=100, chunk=50000)}


def start_model(cfg, cbx, E, W, device):
    """the model to start from, in float64: the one in cfg["init"], or a new one"""
    if cfg["init"]:
        from ..diagnostic.cb_random import load_cb
        return load_cb(cfg["init"], device).train().double()
    torch.manual_seed(cfg["seed"])
    cb_mlp = CBLocalMLP(cfg["hidden"], cfg["form"], depth=cfg["depth"]).to(device)
    cb_mlp.set_elastic(*cbx.elastic())
    cb_mlp.scale.fill_(output_scale(cb_mlp, E, W))
    return cb_mlp.double()


def train(out, given, device):
    cfg = {**CONFIG, **given}
    if cfg["method"] not in ("lbfgs", "bfgs"):
        raise ValueError(f"method {cfg['method']!r}: lbfgs or bfgs")
    if os.path.exists(os.path.join(out, "stage1.pt")):
        raise ValueError(f"{out} already holds a stage1.pt: use a new directory")

    # exact labels, validation sets (the same as train.py's), and the fixed training set
    data = os.path.join(io.REPO, cfg["data"])
    cbx = cx.CBExact(cx.EAM(os.path.join(io.REPO, cfg["potential"]), device), margin=1.6, device=device)
    sets = ls.validation_sets(cbx, os.path.join(data, "strain_bank_val.npz"), cfg["n_val"], emax=cfg["emax"])
    bank = os.path.join(data, "strain_bank_train.npz") if cfg["gen_share"] < 1 else None
    sampler = Sampler(cbx, bank, cfg["gen_share"], cfg["n_strains"], cfg["emax"], seed=cfg["seed"])
    sampler.refresh()
    n = len(sampler.E)

    cb_mlp = start_model(cfg, cbx, sampler.E, sampler.W, device)
    strain_rows = ls.make_rows(cb_mlp, sampler.E, sampler.W, sampler.S, cfg["e0"])        # calculated once, used in every evaluation
    cfg.update(form=cb_mlp.form, hidden=cb_mlp.net.net[0].out_features)                   # what init really holds
    cfg.update(depth=sum(isinstance(layer, torch.nn.Linear) for layer in cb_mlp.net.net) - 1)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.json"), "w") as fh:
        json.dump(cfg, fh, indent=1)

    if cfg["method"] == "bfgs":
        opt = BFGS(cb_mlp.parameters(), max_iter=20)
    else:
        opt = torch.optim.LBFGS(cb_mlp.parameters(), lr=1, max_iter=20, max_eval=25, history_size=cfg["history"],
                                tolerance_grad=0, tolerance_change=0, line_search_fn="strong_wolfe")
    evals, rows, t0 = 0, [], time.time()

    def closure():
        """loss and gradient on the whole training set, in chunks; L-BFGS calls it as often as it needs"""
        nonlocal evals
        evals += 1
        opt.zero_grad()
        total = torch.zeros((), dtype=torch.float64, device=device)
        for i in range(0, n, cfg["chunk"]):
            loss = ls.rows_loss(cb_mlp, strain_rows[i:i + cfg["chunk"]], 1.0, 1.0, cfg["e0"]).sum() / n
            loss.backward()
            total += loss.detach()
        return total

    def log(loss):
        """validate, add a row to log.csv, save stage1.pt"""
        r = ls.validate(cb_mlp, sets)
        minutes = (time.time() - t0) / 60
        rows.append(dict(step=round(evals * n / 8192), evals=evals, minutes=round(minutes, 2), loss=loss, **r))
        with open(os.path.join(out, "log.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, rows[0])
            w.writeheader()
            w.writerows(rows)
        print(f"evals {evals:6,d} {minutes:7.1f} min  loss {loss:.3e}  score {r['score']:.3e} ("
              + ", ".join(f"{k} {r['S_' + k]:.2e}" for k in ls.SETS) + ")", flush=True)
        if not math.isfinite(r["score"]):
            raise FloatingPointError("the score is not finite")
        # the MLP is stored in float32, as train.py's; S0 and C stay float64
        model = {}
        for k, v in cb_mlp.state_dict().items():
            model["cb_mlp." + k] = (v.float() if k.startswith("net.") or k in ("mu", "scale") else v).detach().cpu()
        save(os.path.join(out, "stage1.pt"), dict(model=model, config=cfg, step=rows[-1]["step"], log=rows))
        return r["score"]

    log(float("nan"))                                                                     # the starting point
    next_log = cfg["val_every"]
    while evals < cfg["evals"]:
        before = evals
        opt.step(closure)                                                                 # up to 20 iterations
        stalled = evals - before <= 1                                                     # it found no step to take
        if evals >= next_log or evals >= cfg["evals"] or stalled:
            with torch.enable_grad():
                loss = float(closure())
            evals -= 1                                                                    # only for the log
            log(loss)
            next_log = evals + cfg["val_every"]
        if stalled:
            print(f"{cfg['method']} stalled: no further step lowers the loss")
            break

    # the final score, of the model as stored (float32)
    cb_mlp.net.float()
    score = ls.validate(cb_mlp, sets)["score"]
    print(f"score: {score:.6e}")
    return score


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("settings", nargs="*", metavar="KEY=VALUE")
    ap.add_argument("--config", help="JSON file of settings")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    train(a.out, read_config(a.config, a.settings, CONFIG), a.device)
