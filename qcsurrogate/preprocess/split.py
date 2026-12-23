"""
parse the generator_output.csv file, assigns 80% of meshes to train, 20% val, 20% test (those are the default percentages)
write out the metadata split.json file 
a mesh should contribute only to train or val or test 
it reads the .bin files only to ensure 
    - nodes dont change status (padding --> nonlocal)
    - essential .bin files (such as init_step0000.bin, mesh_static.bin) exist
    - it doesnt read .bin files to actually generate the split.json metadata 

Train / val / test split of the meshes (whole meshes: no mesh contributes to two parts).

    python -m qcsurrogate.preprocess.split BATCH [...] --out batch_200_preprocessed [--seed 0] [--frac 0.8 0.1 0.1]
                                           [--holdout platelet ...] [--jobs 8]

Paths: BATCH names a batch directory in the raw data directory (the repo's raw symlink, io.RAW). split.json
stores only relative paths: meshes as BATCH/MESH, snapshots as file names in their mesh directory.

Meshes come from each batch's generator_output.csv (columns project, cluster_type); a mesh needs its
mesh_static.bin and init_step0000.bin. Each cluster type is shuffled (seeded) and cut by --frac, so every
part has the same mix of types. --holdout TYPE: every mesh of that type goes to the part 'ood' instead
(the other types are split exactly as without it). Meshes whose nonlocal flags change after init_step0000
(QC3D's adaptive nonlocality; node types are fixed per mesh) are then dropped and listed under 'dropped'.
Writes OUT/split.json: {seed, frac, holdout, dropped, train / val / test / ood: {BATCH/MESH: {cluster_type,
snapshots: [[file, stage, step, reallocated], ...]}}}; 'reallocated': QC3D's log says the stage reallocated lats.
"""
import argparse
import csv
import glob
import json
import os
from multiprocessing import Pool

import numpy as np

from .. import io 

PARTS = ("train", "val", "test", "ood")


def find_meshes(batches, root=None):
    """[(BATCH/MESH relative to root, cluster_type)] in generator_output.csv order, meshes with their first snapshot"""
    root, out = io.raw_root(root), []
    for b in batches:
        if os.path.isabs(b):
            raise ValueError(f"batch {b!r}: give it relative to the root ({root!r})")
        with open(os.path.join(root, b, "generator_output.csv")) as fh:
            rows = list(csv.DictReader(fh))
        for r in rows:
            m = os.path.normpath(os.path.join(b, r["project"]))
            if all(os.path.exists(os.path.join(root, m, f)) for f in ("mesh_static.bin", "init_step0000.bin")):
                out.append((m, r["cluster_type"]))
    return out


def assign(meshes, seed=0, frac=(0.8, 0.1, 0.1), holdout=()):
    """{part: [(mesh_dir, cluster_type)]}: per cluster type (sorted), shuffle and cut by frac; held-out types -> ood"""
    rng = np.random.default_rng(seed)
    parts = {p: [] for p in PARTS}
    for ct in sorted({c for _, c in meshes}):
        ms = [m for m in meshes if m[1] == ct]
        rng.shuffle(ms)                          # also for held-out types: the others' split does not depend on it
        if ct in holdout:
            parts["ood"] += ms
            continue
        n_tr, n_va = round(frac[0] * len(ms)), round(frac[1] * len(ms))
        parts["train"] += ms[:n_tr]
        parts["val"] += ms[n_tr:n_tr + n_va]
        parts["test"] += ms[n_tr + n_va:]
    return parts


def _contains(path, text):
    with open(path, errors="replace") as fh:
        return text in fh.read()


def scan_mesh(mesh_dir):
    """ find meshes where nodes undergo status changes for example padding --> nonlocal
    (snapshots [[path, stage, step, reallocated]], number of snapshots whose nonlocal flags differ from init)"""
    snaps = io.mesh_snapshots(mesh_dir)
    nl0 = io.read_bin(os.path.join(mesh_dir, "init_step0000.bin"), only="nonlocal")[1]["nonlocal"]
    changed = sum(not np.array_equal(io.read_bin(p, only="nonlocal")[1]["nonlocal"], nl0) for p, _, _ in snaps)
    realloc = {s: any(_contains(f, "lats reallocated") for f in glob.glob(os.path.join(mesh_dir, f"log_{s}_*.txt")))
               for s in {s for _, s, _ in snaps}}
    return [[os.path.basename(p), s, k, realloc[s]] for p, s, k in snaps], changed


def build(batches, out, seed=0, frac=(0.8, 0.1, 0.1), holdout=(), jobs=8, root=None):
    root = io.raw_root(root)
    parts = assign(find_meshes(batches, root), seed, frac, holdout)
    flat = [(p, d, ct) for p in PARTS for d, ct in parts[p]]
    with Pool(jobs) as pool:
        scans = pool.map(scan_mesh, [os.path.join(root, d) for _, d, _ in flat])
    split = dict(seed=seed, frac=list(frac), holdout=list(holdout), dropped=[], **{p: {} for p in PARTS})
    for (p, d, ct), (snaps, changed) in zip(flat, scans):
        if changed:
            split["dropped"].append(dict(mesh=d, part=p, snapshots=len(snaps), changed=changed))
        else:
            split[p][d] = dict(cluster_type=ct, snapshots=snaps)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "split.json"), "w") as f:
        json.dump(split, f, indent=1)
    for p in PARTS:
        print(f"{p:5s} {len(split[p]):5d} meshes, {sum(len(v['snapshots']) for v in split[p].values()):6d} snapshots")
    print(f"dropped (nonlocal flags change): {[x['mesh'] for x in split['dropped']]}")
    return split


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("batches", nargs="+", help="batch directories in raw/")
    ap.add_argument("--out", default="ef_data")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frac", type=float, nargs=3, default=[0.8, 0.1, 0.1])
    ap.add_argument("--holdout", nargs="*", default=[], help="cluster types moved to the part 'ood'")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    build(a.batches, a.out, a.seed, tuple(a.frac), tuple(a.holdout), a.jobs)
