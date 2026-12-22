"""efgnn.io tests.

    python -m pytest tests/test_io.py                     synthetic files (no data needed)
    python tests/test_io.py MESH_DIR [OLD_CODE_DIR]       real snapshots vs the old qc3d_bin.load
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from qcsurrogate import io  # noqa: E402

INV = {np.dtype(v).str: k for k, v in io.DTYPES.items()}


def write_bin(path, meta, arrays):
    """a v3 file (the writer the tests need; QC3D writes the real ones): (n, 3) arrays stored as Fortran (3, n)"""
    lines = ["QC3D-VACANCY-DATA v3"] + [f"{k}={v}" for k, v in meta.items()]
    for name, a in arrays.items():
        lines.append(f"array {name} {INV[a.dtype.str]} " + " ".join(map(str, a.shape[::-1])))
    with open(path, "wb") as fh:
        fh.write(("\n".join(lines) + "\nEND_HEADER\n").encode("ascii"))
        for a in arrays.values():
            fh.write(np.ascontiguousarray(a).tobytes())


def make_mesh(d, n=7, rng=np.random.default_rng(0)):
    X = rng.normal(size=(n, 3))
    edges = np.array([[1, 2], [2, 3], [3, 4]], "<i4")
    write_bin(os.path.join(d, "mesh_static.bin"), {"numnp": n},
              {"X": X.astype("<f8"), "edges": edges, "dist_vac": np.zeros(n, "<f4")})
    snap = {"u": rng.normal(size=(n, 3)).astype("<f4"), "f": rng.normal(size=(n, 3)).astype("<f4"),
            "gf": rng.normal(size=(n, 3)).astype("<f4"), "energy": rng.normal(size=n).astype("<f4"),
            "nalpha": np.ones(n, "<f4"), "nonlocal": (np.arange(n) < 3).astype("i1"),
            "bc_mask": np.array([0, 7, 1, 0, 0, 0, 2][:n], "<i4"), "dist_surf": np.zeros(n, "<f4")}
    for name in ("init_step0000", "tension_step0003"):
        write_bin(os.path.join(d, name + ".bin"), {"numnp": n, "static_file": "mesh_static.bin"}, snap)
    return X, edges, snap


def test_roundtrip(tmp_path):
    X, edges, snap = make_mesh(str(tmp_path))
    d = io.load_snapshot(str(tmp_path / "tension_step0003.bin"))
    assert np.array_equal(d["X"], X)
    assert np.allclose(d["x"], X + snap["u"].astype(np.float64))
    assert np.array_equal(d["e"], snap["energy"].astype(np.float64))
    assert np.array_equal(d["nl"], snap["nonlocal"].astype(bool))
    assert np.array_equal(d["edges"], edges - 1)                       # 0-based
    assert d["meta"]["static_file"] == "mesh_static.bin" and d["meta"]["numnp"] == "7"
    _, one = io.read_bin(str(tmp_path / "init_step0000.bin"), only="nonlocal")
    assert list(one) == ["nonlocal"] and np.array_equal(one["nonlocal"], snap["nonlocal"])
    assert [(s, k) for _, s, k in io.mesh_snapshots(str(tmp_path))] == [("init", 0), ("tension", 3)]


def test_snapshot_type():
    assert [io.snapshot_type("init", k) for k in (0, 1, 2)] == list(io.SNAPSHOT_TYPES[:3])
    assert io.snapshot_type("shear", 4) == "strained unrelaxed" and io.snapshot_type("shear", 5) == "strained partly relaxed"


def compare_with_old(mesh_dir, old_dir):
    """every snapshot of a real mesh: efgnn.io vs the old qc3d_bin.load, array by array"""
    sys.path.insert(0, old_dir)
    import qc3d_bin
    keys = ("X", "x", "f", "gf", "e", "nalpha", "nl", "bc_mask")
    for path, stage, step in io.mesh_snapshots(mesh_dir):
        new, old = io.load_snapshot(path), qc3d_bin.load(path)
        bad = [k for k in keys if not np.array_equal(new[k], old[k])]
        bad += [] if np.array_equal(new["edges"], old["edges"] - 1) else ["edges"]
        print(f"{os.path.basename(path)}: {len(new['e'])} nodes, {io.snapshot_type(stage, step):24s} "
              + ("identical" if not bad else f"DIFFER: {bad}"))
        assert not bad


if __name__ == "__main__":
    compare_with_old(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else os.getcwd())
