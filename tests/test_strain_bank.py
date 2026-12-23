"""qcsurrogate.preprocess.strain_bank tests (synthetic meshes, no data needed).

    python -m pytest tests/test_strain_bank.py
"""
import csv
import json
import os
import sys

import numpy as np
import torch
from scipy.spatial import Delaunay

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qcsurrogate import cbexact as cx  # noqa: E402
from qcsurrogate.preprocess import split as sp, strain_bank as sb  # noqa: E402
from test_io import write_bin  # noqa: E402

SMALL, LARGE = np.diag([1.01, 1.0, 0.995]), np.diag([1.08, 1.0, 0.96])     # |E| ~0.01 and ~0.09


def make_mesh(d, rng):
    """a jittered 8x8x8 grid, its Delaunay elements, nonlocal nodes near the centre; snapshots: init (no strain),
    tension_step0000 (SMALL) and tension_step0001 (LARGE), homogeneous"""
    os.makedirs(d)
    g = np.arange(8, dtype=float) * 2.0
    X = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3) + rng.normal(0, 0.1, (512, 3))
    np.savez(os.path.join(d, "mesh_tets.npz"), tets=Delaunay(X).simplices.astype(np.int32))
    n = len(X)
    write_bin(os.path.join(d, "mesh_static.bin"), {"numnp": n},
              {"X": X.astype("<f8"), "edges": np.zeros((1, 2), "<i4"), "dist_vac": np.zeros(n, "<f4")})
    nl = (np.linalg.norm(X - X.mean(0), axis=1) < 3.5).astype("i1")
    for name, F in (("init_step0000", np.eye(3)), ("tension_step0000", SMALL), ("tension_step0001", LARGE)):
        snap = {"u": (X @ F.T - X).astype("<f4"), "f": np.zeros((n, 3), "<f4"), "gf": np.zeros((n, 3), "<f4"),
                "energy": np.zeros(n, "<f4"), "nalpha": np.ones(n, "<f4"), "nonlocal": nl,
                "bc_mask": np.zeros(n, "<i4"), "dist_surf": np.zeros(n, "<f4")}
        write_bin(os.path.join(d, name + ".bin"), {"numnp": n, "static_file": "mesh_static.bin"}, snap)
    return X, nl.astype(bool)


def test_element_strains():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 3)) * 3
    T = Delaunay(X).simplices
    Dinv = np.linalg.inv(np.stack([X[T[:, k]] - X[T[:, 0]] for k in (1, 2, 3)], axis=2))
    x = X + rng.normal(0, 0.05, X.shape)
    E = cx.element_strain(torch.tensor(x), torch.tensor(T), torch.tensor(Dinv)).numpy()
    ref = np.stack([E[:, 0, 0], E[:, 1, 1], E[:, 2, 2], E[:, 1, 2], E[:, 0, 2], E[:, 0, 1]], 1)
    assert np.abs(sb.element_strains(x, T, Dinv) - ref).max() < 1e-13


def test_bank(tmp_path):
    root, rng = str(tmp_path / "raw"), np.random.default_rng(1)
    os.makedirs(os.path.join(root, "batch"))
    with open(os.path.join(root, "batch", "generator_output.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, ["project", "cluster_type"])
        w.writeheader()
        for k in range(4):
            make_mesh(os.path.join(root, "batch", f"mesh_{k}"), rng)
            w.writerow(dict(project=f"mesh_{k}", cluster_type="random"))
    data = str(tmp_path / "ef_data")
    sp.build(["batch"], data, frac=(1.0, 0.0, 0.0), jobs=2, root=root)
    bank, meta = sb.build(data, "train", threshold=0.05, frac=0.25, seed=3, jobs=2, root=root)
    assert meta["meshes"] == [f"batch/mesh_{k}" for k in range(4)]
    assert meta["elements_seen"] > 0 and not any(os.path.isabs(m) for m in meta["meshes"])
    snapf = np.array([meta["snapshots"][m][s] for m, s in zip(bank["mesh"], bank["snap"])])
    large, mixed = snapf == "tension_step0001.bin", bank["mixed"]
    assert np.all(bank["q"][mixed | large] == 1) and np.all(bank["q"][~mixed & ~large] == 0.25)
    en = np.sqrt((bank["E"][:, :3] ** 2).sum(1) + 2 * (bank["E"][:, 3:] ** 2).sum(1))
    assert np.all(en[large] > 0.05) and np.all(en[snapf == "tension_step0000.bin"] < 0.05)
    # every element of the large-strain snapshot is kept: as many as the init snapshot's mixed + local before thinning
    n_el = [len(sb.mesh_elements(os.path.join(root, m))[0]) for m in meta["meshes"]]
    assert large.sum() == sum(n_el)
    # thinned snapshots: ~frac of the local elements, and 1 / q recovers the natural count (statistically)
    for f in ("init_step0000.bin", "tension_step0000.bin"):
        sel = snapf == f
        assert abs((1 / bank["q"][sel]).sum() / sum(n_el) - 1) < 0.1
    again, _ = sb.build(data, "train", threshold=0.05, frac=0.25, seed=3, jobs=2, root=root)
    assert all(np.array_equal(bank[k], again[k]) for k in sb.FIELDS)          # reproducible
    with open(os.path.join(data, "strain_bank_train.json")) as fh:
        assert json.load(fh)["kept"] == len(bank["q"])
