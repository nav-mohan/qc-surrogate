"""Reading QC3D-VACANCY-DATA v3 snapshots (.bin + <prefix>_static.bin).

A snapshot file: an ASCII header (first line: format name; then "key=value" metadata lines and
"array NAME DTYPE DIM..." lines, Fortran dimension order; last line END_HEADER), then the arrays'
raw bytes in header order. The static file (named by the snapshot's static_file key) holds what
never changes during a run: reference positions X, FEM edges, distance to the vacancies.
"""
import glob
import os
import re

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(REPO, "raw")        # committed symlink raw -> ../qc3d-raw (per machine: ../qc3d-raw -> the data)
DTYPES = {"float64": "<f8", "float32": "<f4", "int32": "<i4", "int8": "i1"}
SNAPSHOT_TYPES = ("init unrelaxed", "init partly relaxed", "init relaxed", "strained unrelaxed", "strained partly relaxed")
_static_cache = {}

def raw_root(root=None):
    """the raw data directory (default: the repo's raw symlink); fails loudly if it does not resolve"""
    root = RAW if root is None else root
    if not os.path.isdir(root):
        raise FileNotFoundError(f"raw data directory {root} not found (raw -> ../qc3d-raw: create ../qc3d-raw "
                                f"next to the repo, a symlink to this machine's data)")
    return root

def read_bin(path, only=None):
    """
    returns metadata and data of 1 .bin file
    metadata looks like this 
        {'step': '6', 'static_file': 'mesh_static.bin', 'numnp': '62449', 'bc_id': '3', 'bc_value': '2.225E+01', 'perturb_sigma': '4.01E-02', 'perturb_seed': '433', 'num_nonlocal': '13025', 'num_constrained': '276', 'max_free_force': '2.06710E+00'}
    arrays is actually arranged as a dict. each key is an array of length `numnp`
        dict_keys(['u', 'f', 'gf', 'energy', 'nalpha', 'dist_surf', 'nonlocal', 'bc_mask'])
    """
    with open(path, "rb") as fh:
        head = b""
        while b"END_HEADER\n" not in head:
            chunk = fh.read(1 << 16)
            if not chunk:
                raise ValueError(f"{path}: no END_HEADER")
            head += chunk
        end = head.index(b"END_HEADER\n") + len(b"END_HEADER\n")
        meta, specs = {}, []
        for line in head[:end].decode("ascii").splitlines()[1:-1]:
            if line.startswith("array "):
                tok = line.split()
                specs.append((tok[1], np.dtype(DTYPES[tok[2]]), [int(t) for t in tok[3:]]))
            elif "=" in line:
                k, v = line.split("=", 1)
                meta[k] = v
        arrays, off = {}, end
        for name, dt, dims in specs:
            n = int(np.prod(dims))
            if only is None or name == only:
                fh.seek(off)
                a = np.frombuffer(fh.read(n * dt.itemsize), dtype=dt)
                if a.size != n:
                    raise ValueError(f"{path}: array {name} truncated")
                arrays[name] = a.reshape(dims[::-1]) if len(dims) > 1 else a   # Fortran (3, n) -> (n, 3)
            off += n * dt.itemsize
        if only is None and off != os.path.getsize(path):
            raise ValueError(f"{path}: size does not match the arrays listed in the header")
        if only is not None and only not in arrays:
            raise ValueError(f"{path}: no array {only!r}")
    return meta, arrays


def read_static(mesh_dir, name="mesh_static.bin"):
    """
    just a wrapper around the above read_bin method for parsing a _static.bin file 
    we assume mesh-connectivity and node-status do not change during simulation. so those can be cached.
    returns (metadata, arrays) of a mesh's static file, cached per process
    """
    path = os.path.abspath(os.path.join(mesh_dir, name))
    if path not in _static_cache:
        _static_cache[path] = read_bin(path)
    return _static_cache[path]


def load_snapshot(path):
    """one snapshot as a dict of float64 / int / bool arrays (n nodes):
    x, X (n, 3) deformed / reference positions; f, gf (n, 3) force, ghost force; e, nalpha (n,);
    nl (n,) bool nonlocal; bc_mask (n,) int, bits 0/1/2 = prescribed x/y/z; edges (m, 2) 0-based;
    meta: snapshot metadata with the static metadata merged in"""
    meta, a = read_bin(path)
    smeta, s = read_static(os.path.dirname(os.path.abspath(path)), meta["static_file"])
    if int(smeta["numnp"]) != int(meta["numnp"]):
        raise ValueError(f"{path}: numnp {meta['numnp']} != {meta['static_file']} ({smeta['numnp']})")
    X = s["X"].astype(np.float64)
    return dict(meta={**smeta, **meta}, X=X, x=X + a["u"].astype(np.float64),
                f=a["f"].astype(np.float64), gf=a["gf"].astype(np.float64),
                e=a["energy"].astype(np.float64), nalpha=a["nalpha"].astype(np.float64),
                nl=a["nonlocal"].astype(bool), bc_mask=a["bc_mask"].astype(np.int64),
                edges=s["edges"].astype(np.int64) - 1)


def mesh_snapshots(mesh_dir):
    """[(path, stage, step)] of every <stage>_stepNNNN.bin snapshot of a mesh, sorted"""
    out = []
    for f in sorted(glob.glob(os.path.join(mesh_dir, "*_step[0-9][0-9][0-9][0-9].bin"))):
        m = re.match(r"(\w+)_step(\d{4})\.bin$", os.path.basename(f))
        out.append((f, m.group(1), int(m.group(2))))
    return out


def snapshot_type(stage, step):
    """init_step0000/1/2: unrelaxed / partly relaxed / relaxed; strained stages: even step = right after
    the load step (unrelaxed), odd step = after the 400-call relaxation (partly relaxed)"""
    if stage == "init":
        return SNAPSHOT_TYPES[min(int(step), 2)]
    return SNAPSHOT_TYPES[3] if int(step) % 2 == 0 else SNAPSHOT_TYPES[4]
