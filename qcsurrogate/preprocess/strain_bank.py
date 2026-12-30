"""
generates the "strain-bank" - a collection of tet-elements which would be useful for our training 
the snapshots by default have ~93% small-strain local elements, 7% mixed
most of our errors are in a few high-strain elements and mixed-elements
so sampling tets from the snapshots naively would under-represent high-strains and mixed
we scan through all snapshots and keep 
    only 2% of small-strain local elements (this is what i mean by "thinning")
    all mixed elements 
    all local elements with |E| > THRESHOLD (tail region)
ran it with THRESHOLD 0.08 to get 
    26.8 M small-strain local
    97.4 M mixed
    1.4M high strain local
the bank is written out as an NPZ file of all the snapshots we kept and an associated JSON metadata file
    NPZ file is ~ 4.8 GB for THRESHOLD 0.08

The strain bank for stage 1: element strains of the training snapshots, thinned where they are common.

    python -m qcsurrogate.preprocess.strain_bank ef_data [--part train] [--threshold 0.08] [--frac 0.02] [--seed 0] [--jobs 8]

Elements: every element of a mesh with at least one local or padding node (elements with only nonlocal
nodes carry no Cauchy-Born energy), from MESH/mesh_tets.npz; 'mixed' = at least one nonlocal node (node
types from init_step0000, fixed per mesh). For every snapshot of every mesh of the split part, each element's
Green-Lagrange strain E is kept with probability
    q = 1      mixed elements, and local elements with |E| > threshold (Frobenius)
    q = frac   the other local elements
drawn with a seeded generator per (mesh, snapshot): the bank is reproducible. Weighting element k by 1 / q_k
recovers the natural distribution of all elements; any sampling rule can be applied later.
Writes DATA/strain_bank_<part>.npz:
    E (n, 6) float32   E11, E22, E33, E23, E13, E12 (crystal frame = mesh axes; tensor shears)
    q (n,) float32     keep probability;   vol (n,) float32  element reference volume in atoms (|det Dm| / 6 / V)
    mixed (n,) bool;   mesh (n,) int32, snap (n,) int32  indices into the lists in DATA/strain_bank_<part>.json
and DATA/strain_bank_<part>.json: settings, counts, meshes (relative BATCH/MESH) and their snapshot files.
"""
import argparse
import json
import os
from multiprocessing import Pool

import numpy as np

from .. import io

A0 = 4.0318 # lattice-constant of Al for this EAM potential
V_ATOM = A0 ** 3 / 4 # volume of an atom in FCC is 0.25*a^3
FIELDS = ("E", "q", "vol", "mixed", "mesh", "snap")


def mesh_elements(mesh_dir):
    """
    filter and precompute reference geometry 
    X: reference configuration 
    T: Tetrahedral element connectivity 
    nl: boolean nonlocal node flag from init_step0000.bin (fixed per mesh, guaranteed by split.py)
    it drops tets that are purely nonlocal. keeps only local, padding, and mixed. 
    flags any mixed elements (tets with atleast 1 nonlocal node)
    Dm : reference shape matrix made up of [[X1-X0],[X2-X0],[X3-X0]] helps with computing def-grad quickly across all snapshots
    det(Dm)/(6*V_ATOM): ref-config volume in units of atoms

    (T (m, 4), Dinv (m, 3, 3), mixed (m,), vol (m,)) of the elements with a local or padding node"""
    X = io.read_static(mesh_dir)[1]["X"].astype(np.float64)
    T = np.load(os.path.join(mesh_dir, "mesh_tets.npz"))["tets"].astype(np.int64)
    nl = io.read_bin(os.path.join(mesh_dir, "init_step0000.bin"), only="nonlocal")[1]["nonlocal"].astype(bool)
    nlT = nl[T]
    keep = ~nlT.all(1)
    T = T[keep]
    Dm = np.stack([X[T[:, k]] - X[T[:, 0]] for k in (1, 2, 3)], axis=2)
    return T, np.linalg.inv(Dm), nlT[keep].any(1), np.abs(np.linalg.det(Dm)) / 6.0 / V_ATOM


def element_strains(x, T, Dinv):
    """
    computes green-lagrange strain E
    x: deformed config 
    uses x to evaluate def-grad from earlier computed Dinv and then evaluated E = 0.5(F.F - I)
    returns the 6 independant components of E: E11,E22,E33,E23,E13,E12
    (m, 6) strain components of elements T at positions x (as cbexact.element_strain, numpy)"""
    xe = x[T]
    F = np.transpose(xe[:, 1:] - xe[:, :1], (0, 2, 1)) @ Dinv
    E = 0.5 * (np.transpose(F, (0, 2, 1)) @ F - np.eye(3))
    return np.stack([E[:, 0, 0], E[:, 1, 1], E[:, 2, 2], E[:, 1, 2], E[:, 0, 2], E[:, 0, 1]], 1)


def bank_mesh(job):
    """
    thinning with importance-sampling probability q
    loops over every snapshot f of a mesh 
        reads displacement u
        computes strain E
        compute frobenius norm |E| -- this is what we sample on p(|E|) -- but maybe we should be sampling on each componenet E_{ij}
        based on |E| assign a "keep" probability 
            if |E| > THRESHOLD (default 0.08) then keep it with probability 1
            if element is mixed then keep it with probabiltiy 1
            if element is local but |E| < THRESHOLD then keep with probability q (default 2%)

    the kept strains of one mesh (dict of arrays)"""
    mesh_dir, mesh_id, files, threshold, frac, seed = job
    T, Dinv, mixed, vol = mesh_elements(mesh_dir)
    X = io.read_static(mesh_dir)[1]["X"].astype(np.float64)
    out = {k: [] for k in FIELDS}
    for j, f in enumerate(files):
        u = io.read_bin(os.path.join(mesh_dir, f), only="u")[1]["u"].astype(np.float64)
        e = element_strains(X + u, T, Dinv)
        en = np.sqrt((e[:, :3] ** 2).sum(1) + 2 * (e[:, 3:] ** 2).sum(1))
        q = np.where(mixed | (en > threshold), 1.0, frac)
        k = np.random.default_rng([seed, mesh_id, j]).random(len(q)) < q
        for name, v in (("E", e[k].astype(np.float32)), ("q", q[k].astype(np.float32)), ("vol", vol[k].astype(np.float32)),
                        ("mixed", mixed[k]), ("mesh", np.full(k.sum(), mesh_id, np.int32)), ("snap", np.full(k.sum(), j, np.int32))):
            out[name].append(v)
    return {name: np.concatenate(v) for name, v in out.items()}, len(T) * len(files)


def build(data_dir, part="train", threshold=0.08, frac=0.02, seed=0, jobs=8, root=None):
    """
    Run the above desribed process in parallel 
    save the "bank" of tet-elements to NPZ file along with JSON metadata
    """
    root = io.raw_root(root)
    with open(os.path.join(data_dir, "split.json")) as fh:
        meshes = json.load(fh)[part]
    keys = sorted(meshes)
    files = [[f for f, _, _, _ in meshes[m]["snapshots"]] for m in keys]
    jobs_ = [(os.path.join(root, m), i, files[i], threshold, frac, seed) for i, m in enumerate(keys)]
    parts, n_all = [], 0
    with Pool(jobs) as pool:
        for i, (arrs, n) in enumerate(pool.imap(bank_mesh, jobs_)):
            parts.append(arrs)
            n_all += n
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(keys)} meshes", flush=True)
    bank = {name: np.concatenate([p[name] for p in parts]) for name in FIELDS}
    np.savez(os.path.join(data_dir, f"strain_bank_{part}.npz"), **bank)
    meta = dict(part=part, threshold=threshold, frac=frac, seed=seed, elements_seen=int(n_all), kept=int(len(bank["q"])),
                kept_mixed=int(bank["mixed"].sum()), kept_full=int((bank["q"] == 1).sum()), meshes=keys, snapshots=files)
    with open(os.path.join(data_dir, f"strain_bank_{part}.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(f"{part}: {n_all:,} elements in {len(keys)} meshes; kept {meta['kept']:,} ({meta['kept_mixed']:,} mixed, "
          f"{meta['kept_full']:,} with q = 1); natural count recovered: {float((1 / bank['q']).sum()):,.0f}")
    return bank, meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir")
    ap.add_argument("--part", default="train")
    ap.add_argument("--threshold", type=float, default=0.08)
    ap.add_argument("--frac", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    build(a.data_dir, a.part, a.threshold, a.frac, a.seed, a.jobs)
