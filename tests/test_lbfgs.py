"""qcsurrogate.stage1.lbfgs tests (synthetic potential and banks, no data needed).

    python -m pytest tests/test_lbfgs.py
"""
import csv
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qcsurrogate import cbexact as cx  # noqa: E402
from qcsurrogate.diagnostic.cb_random import load_cb  # noqa: E402
from qcsurrogate.stage1 import lbfgs, loss as ls, train as tr  # noqa: E402
from test_train import SMALL, repo  # noqa: E402, F401

SET = dict(data="data", potential="syn.eam.alloy", n_val=1000, n_strains=2000, evals=100, val_every=25, chunk=700)


def losses(d):
    with open(os.path.join(d, "log.csv")) as fh:
        return [float(r["loss"]) for r in csv.DictReader(fh)][1:]                         # the first row has none


def test_bfgs(repo):  # noqa: F811
    """full BFGS in the same script: learns, and gets lower than L-BFGS with a short memory at equal work"""
    b, m = str(repo / "bfgs"), str(repo / "short")
    lbfgs.train(b, {**SET, "hidden": 16, "evals": 300, "method": "bfgs"}, "cpu")
    lbfgs.train(m, {**SET, "hidden": 16, "evals": 300, "history": 3}, "cpu")
    assert losses(b)[-1] < 0.1 * losses(b)[0] and losses(b)[-1] < losses(m)[-1]
    with pytest.raises(ValueError):
        lbfgs.train(str(repo / "x"), {**SET, "method": "newton"}, "cpu")


def test_scratch_and_polish(repo):  # noqa: F811
    s = str(repo / "scratch")
    score = lbfgs.train(s, {**SET, "hidden": 32}, "cpu")
    assert losses(s)[-1] < 0.5 * losses(s)[0]
    with pytest.raises(ValueError):                                                       # never overwrites a model
        lbfgs.train(s, SET, "cpu")
    # the diagnostics read the checkpoint and find the same score
    cbx = cx.CBExact(cx.EAM(str(repo / "syn.eam.alloy")), margin=1.6)
    sets = ls.validation_sets(cbx, str(repo / "data" / "strain_bank_val.npz"), 1000)
    assert abs(ls.validate(load_cb(os.path.join(s, "stage1.pt"), "cpu"), sets)["score"] / score - 1) < 1e-5
    # polish a model of train.py: starts from its score, lowers the loss, keeps its width
    a, p = str(repo / "adam"), str(repo / "polish")
    trained = tr.train(a, {**SMALL, "steps": 200}, "cpu")
    lbfgs.train(p, {**SET, "init": os.path.join(a, "stage1.pt")}, "cpu")
    with open(os.path.join(p, "log.csv")) as fh:
        assert abs(float(next(csv.DictReader(fh))["score"]) / trained - 1) < 1e-4
    assert losses(p)[-1] < losses(p)[0] and load_cb(os.path.join(p, "stage1.pt"), "cpu").net.net[0].out_features == 32
