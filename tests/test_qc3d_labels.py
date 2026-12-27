"""qcsurrogate.diagnostic.qc3d_labels tests (a synthetic mesh with labels calculated independently, no data needed).

    python -m pytest tests/test_qc3d_labels.py
"""
import json
import os
import sys

import numpy as np
import torch
from scipy.spatial import Delaunay

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qcsurrogate import cbexact as cx  # noqa: E402
from qcsurrogate.diagnostic import qc3d_labels as ql  # noqa: E402
from test_cbexact import write_setfl  # noqa: E402
from test_io import write_bin  # noqa: E402


def node_energies(x, X, T, w, nl, cbx):
    """QC3D's node energies by plain loops over elements and atoms"""
    e = np.zeros(len(x))
    for t, wt in zip(T, w):
        F = (x[t[1:]] - x[t[0]]).T @ np.linalg.inv((X[t[1:]] - X[t[0]]).T)
        W = float(cbx.W(torch.tensor(0.5 * (F.T @ F - np.eye(3)))[None])[0])
        for a, wa in zip(t, wt):
            e[a] += 0.0 if nl[a] else wa * W
    for i in np.flatnonzero(nl):
        r = np.linalg.norm(np.delete(x, i, 0) - x[i], axis=1)
        r = torch.tensor(r[r < cbx.eam.rc])
        e[i] = float(cbx.eam.F(cbx.eam.rho(r).sum()[None])[0] + 0.5 * cbx.eam.phi(r).sum()) - cbx.e_ref
    return e


def test_labels(tmp_path, capsys):
    pot, root, data = str(tmp_path / "syn.eam.alloy"), tmp_path / "raw", tmp_path / "data"
    d = root / "batch" / "mesh_0"
    d.mkdir(parents=True)
    data.mkdir()
    write_setfl(pot)
    cbx, rng = cx.CBExact(cx.EAM(pot), margin=1.5), np.random.default_rng(0)
    g = np.arange(4) * 2.85
    X = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3) + rng.normal(0, 0.1, (64, 3))
    T, n = Delaunay(X).simplices, 64
    T = T[[np.linalg.cond(X[t[1:]] - X[t[0]]) < 20 for t in T]]
    vs = rng.uniform(1, 5, (len(T), 4))
    nl = np.linalg.norm(X - X.mean(0), axis=1) < 3
    u = (X @ np.diag([0.03, -0.01, 0.0]) + rng.normal(0, 0.03, X.shape)).astype("<f4")
    x = X + u.astype(float)
    e = node_energies(x, X, T, vs / ql.V_ATOM, nl, cbx)
    f, h = np.zeros((n, 3)), 1e-5
    for i in range(n):
        for k in range(3):
            dx = np.zeros((n, 3))
            dx[i, k] = h
            f[i, k] = -(node_energies(x + dx, X, T, vs / ql.V_ATOM, nl, cbx).sum()
                        - node_energies(x - dx, X, T, vs / ql.V_ATOM, nl, cbx).sum()) / (2 * h)
    gf, na = rng.normal(size=(n, 3)), rng.uniform(1, 3, n)
    np.savez(d / "mesh_tets.npz", tets=T.astype(np.int32))
    np.savez(d / "mesh_volsect.npz", volsect=vs)
    write_bin(d / "mesh_static.bin", {"numnp": n}, {"X": X, "edges": np.zeros((1, 2), "<i4"), "dist_vac": np.zeros(n, "<f4")})
    e2 = e.copy()
    e2[np.flatnonzero(~nl)[5]] += 0.01                                                     # a wrong label
    for name, en in (("init_step0000", e), ("tension_step0000", e2)):
        write_bin(d / f"{name}.bin", {"numnp": n, "static_file": "mesh_static.bin"},
                  {"u": u, "f": (f + gf).astype("<f8"), "gf": gf, "energy": en, "nalpha": na,
                   "nonlocal": nl.astype("i1"), "bc_mask": np.zeros(n, "<i4"), "dist_surf": np.zeros(n, "<f4")})
    for snaps, ok in ((["init_step0000.bin"], True), (["init_step0000.bin", "tension_step0000.bin"], False)):
        with open(data / "split.json", "w") as fh:
            json.dump({"train": {"batch/mesh_0": {"snapshots": [[s, 0, 0, 0] for s in snaps]}}}, fh)
        st, top = ql.run(str(data), "train", 1, str(tmp_path / "out"), pot, "cpu", root=str(root))
        assert st[0].sum() == n * len(snaps) and top[1].max() < 1e-6 and st[4].sum() > 1e-3
        assert (top[0].max() < 1e-10) if ok else (0.003 < top[0].max() < 0.0101)
    assert f"node {np.flatnonzero(~nl)[5]}:" in capsys.readouterr().out
    assert (tmp_path / "out.png").exists()
    # labels of unrounded positions, displacements stored as float32 (shifted by 40 A: a rounding of ~1e-6 A):
    # the difference is the rounding, and the rounding estimate has its size (one draw, few nodes: within a factor 3)
    shift = np.array([40.0, 0.0, 0.0])
    w = vs / ql.V_ATOM
    ut = u.astype(float) + shift + rng.uniform(-1e-5, 1e-5, u.shape)
    write_bin(d / "shear_step0000.bin", {"numnp": n, "static_file": "mesh_static.bin"},
              {"u": ut.astype("<f4"), "f": f + gf, "gf": gf, "energy": node_energies(X + ut, X, T, w, nl, cbx), "nalpha": na,
               "nonlocal": nl.astype("i1"), "bc_mask": np.zeros(n, "<i4"), "dist_surf": np.zeros(n, "<f4")})
    with open(data / "split.json", "w") as fh:
        json.dump({"train": {"batch/mesh_0": {"snapshots": [["shear_step0000.bin", 0, 0, 0]]}}}, fh)
    st, _ = ql.run(str(data), "train", 1, str(tmp_path / "out"), pot, "cpu", draws=20, root=str(root))
    assert 0.3 < (st[2].sum() / st[3].sum()) ** 0.5 < 3 and st[3].sum() > 0

