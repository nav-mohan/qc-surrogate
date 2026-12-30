"""
main training loop for stage-1 CB-MLP using the RAD sampler from sampler.py 

CONFIG, read_config 
    - a single CONGIF dictionary with defaults. 
    - gen_share: percentage of samples from strain-bank vs random on-the-fly generated samples
    - pool : size of pool
    - refresh: how often to draw a fresh 1M sample 
    - warmup: what fraction of `steps` should be dedicated for warmup i.e unweighted refreshing of pools
    - c : p_i = s_i/mean(s_i) + c. c is a constant probability so that we dont stop drawing strains the MLP has learned well lest it forgets 
    - emax : used when drawing/generating a train/validation dataset. The maximum |E|
    - e0 : the floor of the loss function to prevent division by 0
    - p_ratio: loss funciton, ratio of p_S/p_W. starts out at 50,000. decays to 1.0 with LR
    - lr : learning rate
    - weight_decay: adam optimizer 
    - batch: batch-size
    - steps: number of training steps (like epochs, one step is one mini-batch)
    - minutes : a time budget. if > 0 then it replaces steps. implemented in anticipation of autoresearch 
    - val_every: evaluate model on validaiton dataset every 5000 steps
    - n_val: size of validation dataset that was drawn/generated 
    - seed : random seed 

Stage 1: train the Cauchy-Born MLP (cb_mlp) on strains labelled by cbexact.

    python -m qcsurrogate.stage1.train RUN_DIR [--config FILE.json] [KEY=VALUE ...]

Settings: CONFIG below, changed by the file, then by KEY=VALUE (e.g. gen_share=1 seed=2). A RUN_DIR that holds a
checkpoint is resumed with its own settings (give none, or only the same ones).
One step: a mini-batch from the sampler, its loss, AdamW. The learning rate falls as a cosine from lr to 0, and the
loss prefactors follow it (loss.prefactors). Every refresh steps the sampler makes a new pool, drawn from evenly during
the first warmup share of the run, by the model's error afterwards. minutes > 0: the run ends after that much training
time instead of after steps, the cosine stretched to fit (then not reproducible to the last digit).
Writes in RUN_DIR: config.json; log.csv, a row every val_every steps (loss.validate on fixed strains);
stage1_last.pt, to resume from (same rows); stage1.pt, the model at the end. The last line printed is its score.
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
from .sampler import Sampler

CONFIG = dict(
    data="batch_200_preprocessed", potential="raw/Al-LEA.eam.alloy",                      # file/dir paths are relative to the repo
    form="harmonic+sym", hidden=256, depth=2,                                             # model
    gen_share=0.5, pool=1000000, refresh=1000, warmup=0.01, c=1.0, emax=0.30,             # sampler
    e0=0.005, p_ratio=50000.0,                                                            # loss. e0 is the floor. p_ratio: p_s / p_e at the start
    lr=1e-3, weight_decay=0.001, batch=8192, steps=1000000, minutes=0.0,                  # optimizer, length
    val_every=5000, n_val=200000, seed=0)


def read_config(path, pairs):
    """the settings given in the file and as KEY=VALUE, checked against CONFIG"""
    new = {}
    if path:
        with open(path) as fh:
            new.update(json.load(fh))
    for p in pairs:
        k, _, v = p.partition("=")
        new[k] = v if isinstance(CONFIG.get(k), str) else json.loads(v)
    for k, v in new.items():
        if k not in CONFIG:
            raise ValueError(f"unknown setting {k!r}; known: {', '.join(CONFIG)}")
        if isinstance(CONFIG[k], str) != isinstance(v, str) or (isinstance(CONFIG[k], int) and v != int(v)):
            raise ValueError(f"{k}={v!r}: expected a value like {CONFIG[k]!r}")
        new[k] = type(CONFIG[k])(v)
    return new


def output_scale(cb_mlp, E, W):
    """
    estimate cb_mlp.scale (the output scale) 
    cb_mlp.scale is a multiplicative factor that mutiplies all outputs by the cb_mlp so that the targets for the CB-MLP are ~O(1)
    E,W: training dataset. exact labels. 
    cb_mlp.strain_scale is just a constant 0.02 

    the network's output scale that makes its target of order 1 on strains E: the rms of what is left of W after the
    harmonic part, over |e|^2 (form mlp: the rms of W)
    """
    
    # if the CB-MLP is the plain MLP form (without harmonic+sym) then the output scale is just standard-deviation of W
    if cb_mlp.form == "mlp": 
        return float(W.pow(2).mean().sqrt())
    
    m = torch.linalg.matrix_norm(E) > 1e-3 # all the inidices in the dataset that have |E| > 1e-3
    cb_mlp.scale.fill_(0.0) # setting cb_mlp.scale = 0 removes the anhormonic part entirely and gives only the harmonic part which is exactly known
    
    # the anharmonic part -- we are interested in the scale of this quantity
    with torch.no_grad():
        rest = W[m] - cb_mlp.energy(E[m]).double() 
    
    return float((rest / (E[m] / cb_mlp.strain_scale).pow(2).sum((1, 2))).pow(2).mean().sqrt())


def save(path, obj):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)                                                       # never a half-written file


def train(out, given, device, stop_at=None):
    """
    out: output directory 
    given: input configuration
    stop_at: leave at this step, as if interrupted (for the tests)
    """
    
    last = os.path.join(out, "stage1_last.pt") # in case we are resuming an earlier run
    ck = None # last checkpoint if we are resuming an earlier run
    cfg = {**CONFIG, **given}

    # check if we are resuming an earlier run
    if os.path.exists(last):
        ck = torch.load(last, map_location="cpu")
        diff = [k for k in given if given[k] != ck["config"][k]]
        if diff:
            raise ValueError(f"{out} was started with other values of {diff}: use a new directory")
        cfg = ck["config"]

    if cfg["val_every"] % cfg["refresh"]:
        raise ValueError("val_every must be a multiple of refresh")

    os.makedirs(out, exist_ok=True)

    # write out the configuration JSON
    with open(os.path.join(out, "config.json"), "w") as fh:
        json.dump(cfg, fh, indent=1)

    data = os.path.join(io.REPO, cfg["data"])

    # create CBExact and EAM class object. 
    # The EAM object just holds the EAM param-file
    # the CBExact object has a bunch of helper functions for evaluating CB-energy for a strain (it computes it batch-wise)
    # the CBExact object will be used for on-the-fly label generation by the Sampler
    cbx = cx.CBExact(cx.EAM(os.path.join(io.REPO, cfg["potential"]), device), margin=1.6, device=device)
    
    sets = ls.validation_sets(cbx, os.path.join(data, "strain_bank_val.npz"), cfg["n_val"], emax=cfg["emax"])
    
    strain_bank_training_dataset = None
    if cfg["gen_share"] < 1: # if we plan to sample any labels from the strain-bank training-dataset
        strain_bank_training_dataset = os.path.join(data, "strain_bank_train.npz")

    sampler = Sampler(cbx, strain_bank_training_dataset, cfg["gen_share"], cfg["pool"], cfg["emax"], c=cfg["c"], seed=cfg["seed"])
    
    torch.manual_seed(cfg["seed"])
    
    # create the CB-MLP 
    cb_mlp = CBLocalMLP(cfg["hidden"], cfg["form"], depth=cfg["depth"]).to(device)
    
    # initialize the Adam-Optimizer
    opt = torch.optim.AdamW(cb_mlp.parameters(), lr=cfg["lr"], betas=(0.9, 0.999), weight_decay=cfg["weight_decay"])
    
    step = 0
    used = 0.0 
    rows = []
    sampler_info = {}
    
    if ck:
        cb_mlp.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sampler.gen.set_state(ck["rng"])
        step, used, rows = ck["step"], ck["seconds"], ck["log"]
        print(f"resuming {out} at step {step:,}", flush=True)
    else:
        exact_S0, exact_C0 = cbx.elastic() 
        cb_mlp.set_elastic(exact_S0,exact_C0) # this just averages the S0 and C0 over its 48 symmetric permuations
    total, t0 = torch.zeros((), dtype=torch.float64, device=device), time.time()

    def weights():
        weights = {}
        for k,v in cb_mlp.state_dict().items():
            weights["cb_mlp." + k] = v.detach().cpu()
        return weights

    while True:
        seconds = used + time.time() - t0
        done = seconds / (60 * cfg["minutes"]) if cfg["minutes"] > 0 else step / cfg["steps"]    # share of the run, 0 to 1
        x = 0.5 * (1 + math.cos(math.pi * min(done, 1.0)))                                # learning rate / its start
        p = ls.prefactors(x, start=(0.02, 0.02 * cfg["p_ratio"]))
        
        # evaluate validation-loss, write to CSV log file, overwrite stage1_last_checkpoint.pt
        if done >= 1 or (step % cfg["val_every"] == 0 and step > (ck["step"] if ck else 0)): 
            r = ls.validate(cb_mlp, sets)
            n = step - (rows[-1]["step"] if rows else 0)
            rows.append(dict(step=step, minutes=round(seconds / 60, 2), lr=cfg["lr"] * x, loss=float(total) / max(n, 1), **r,
                             max_repeats=sampler_info.get("max_repeats", ""), top_fixed=sampler_info.get("top_fixed", "")))
            total.zero_()
            with open(os.path.join(out, "log.csv"), "w", newline="") as fh:
                w = csv.DictWriter(fh, rows[0])
                w.writeheader()
                w.writerows(rows)
            print(f"step {step:9,d} {seconds / 60:7.1f} min  lr {cfg['lr'] * x:.1e}  loss {rows[-1]['loss']:.2e}  score "
                  f"{r['score']:.3e} (" + ", ".join(f"{k} {r['S_' + k]:.2e}" for k in ls.SETS) + ")", flush=True)
            if not math.isfinite(r["score"]):
                raise FloatingPointError("the score is not finite")
            if done >= 1:
                save(os.path.join(out, "stage1.pt"), dict(model=weights(), config=cfg, step=step, log=rows))
                print(f"score: {r['score']:.6e}")
                return r["score"]
            save(last, dict(model=cb_mlp.state_dict(), opt=opt.state_dict(), rng=sampler.gen.get_state().cpu(), step=step,
                            seconds=seconds, log=rows, config=cfg))

        if step == stop_at:
            return None

        if step % cfg["refresh"] == 0:
            weighted = done >= cfg["warmup"]
            score_lambda = None
            if weighted:
                score_lambda = (lambda E, W, S: ls.strain_errors(cb_mlp, E, W, S, *p, cfg["e0"]))
            sampler_info = sampler.refresh(score_lambda)
            # sampler_info = sampler.refresh((lambda E, W, S: ls.strain_errors(cb_mlp, E, W, S, *p, cfg["e0"])) if weighted else None)
            if step == 0:
                cb_mlp.scale.fill_(output_scale(cb_mlp, sampler.E, sampler.W))
                
        opt.param_groups[0]["lr"] = cfg["lr"] * x
        opt.zero_grad(set_to_none=True)
        loss = ls.strain_loss(cb_mlp, *sampler.batch(cfg["batch"]), *p, cfg["e0"]).mean()
        loss.backward()
        opt.step()
        total += loss.detach()
        step += 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("settings", nargs="*", metavar="KEY=VALUE")
    ap.add_argument("--config", help="JSON file of settings")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    train(a.out, read_config(a.config, a.settings), a.device)
