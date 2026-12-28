"""qcsurrogate.stage1.train tests (synthetic potential and banks, no data needed).

    python -m pytest tests/test_train.py
"""
import csv
import json
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qcsurrogate import cbexact as cx, io  # noqa: E402
from qcsurrogate.diagnostic.cb_random import load_cb  # noqa: E402
from qcsurrogate.stage1 import loss as ls, sampler as sm, train as tr  # noqa: E402
from test_cbexact import write_setfl  # noqa: E402

SMALL = dict(data="data", potential="syn.eam.alloy", hidden=32, pool=4000, refresh=50, batch=256, steps=600, val_every=100,
             n_val=1000, warmup=0.1, lr=3e-3)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """a stand-in for the repo directory with a potential and two banks"""
    write_setfl(str(tmp_path / "syn.eam.alloy"))
    (tmp_path / "data").mkdir()
    for k, part in enumerate(("train", "val")):
        g = torch.Generator().manual_seed(k)
        r = torch.cat([0.03 * torch.rand(3000, 1, 1, generator=g), 0.16 + 0.04 * torch.rand(500, 1, 1, generator=g)])
        E = sm.random_directions(3500, g) * r
        np.savez(tmp_path / "data" / f"strain_bank_{part}.npz", q=np.repeat([0.1, 1.0], [3000, 500]).astype(np.float32),
                 E=E[:, [0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]].numpy().astype(np.float32))
    monkeypatch.setattr(io, "REPO", str(tmp_path))
    return tmp_path


def test_run_and_resume(repo):
    a, b = str(repo / "a"), str(repo / "b")
    score = tr.train(a, SMALL, "cpu")
    with open(os.path.join(a, "log.csv")) as fh:
        rows = list(csv.DictReader(fh))
    assert [int(r["step"]) for r in rows] == [100, 200, 300, 400, 500, 600] and float(rows[-1]["score"]) == score
    assert score < 0.7 * float(rows[0]["score"]) and float(rows[-1]["lr"]) == 0
    # interrupted at 350, after the checkpoint at 300, and resumed: the same weights to the last bit
    assert tr.train(b, SMALL, "cpu", stop_at=350) is None
    assert tr.train(b, {}, "cpu") == score
    A, B = (torch.load(os.path.join(d, "stage1.pt"))["model"] for d in (a, b))
    assert all(torch.equal(A[k], B[k]) for k in A)
    with open(os.path.join(b, "log.csv")) as fh:
        assert [r["step"] for r in csv.DictReader(fh)] == [r["step"] for r in rows]
    with pytest.raises(ValueError):
        tr.train(b, dict(hidden=64), "cpu")
    # the diagnostics read the checkpoint and find the same score
    cbx = cx.CBExact(cx.EAM(str(repo / "syn.eam.alloy")), margin=1.6)
    sets = ls.validation_sets(cbx, str(repo / "data" / "strain_bank_val.npz"), 1000)
    assert abs(ls.validate(load_cb(os.path.join(a, "stage1.pt"), "cpu"), sets)["score"] / score - 1) < 1e-6


def test_forms_time_limit_and_no_bank(repo):
    os.remove(repo / "data" / "strain_bank_train.npz")
    for form in ("mlp", "harmonic"):
        assert tr.train(str(repo / form), {**SMALL, "form": form, "gen_share": 1.0, "steps": 100}, "cpu") > 0
    s = tr.train(str(repo / "t"), {**SMALL, "gen_share": 1.0, "minutes": 0.05}, "cpu")
    ck = torch.load(repo / "t" / "stage1.pt")
    assert s > 0 and 2.9 < 60 * ck["log"][-1]["minutes"] < 6


def test_config(tmp_path):
    f = tmp_path / "c.json"
    f.write_text(json.dumps(dict(hidden=64, lr=1)))
    c = tr.read_config(str(f), ["hidden=128", "gen_share=1", "form=mlp"])
    assert c == dict(hidden=128, lr=1.0, gen_share=1.0, form="mlp") and isinstance(c["lr"], float)
    for bad in ("width=3", "hidden=1.5", "hidden=x"):
        with pytest.raises(ValueError):
            tr.read_config(None, [bad])
