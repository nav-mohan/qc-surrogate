"""
diagnostic script - compare cbexact against QC3D's labels. do they differ by more than rounding error? 


QC3D's own labels against exact Cauchy-Born (cbexact), node by node, on the snapshots the strain bank came from.

    python -m qcsurrogate.diagnostic.qc3d_labels DATA [--part train] [--every 10] [--draws 3] [--out qc3d_labels]

QC3D stores energies and forces per node, not per element, so the strains cannot be compared one by one: every
element strain of a snapshot goes through cbexact, and the results are summed to nodes as QC3D does,
    E_a = sum_e tet_w[e, a] W(E_e)          local and padding nodes (tet_w = volsect / V)
    E_a = the exact EAM energy of the atom   nonlocal nodes (they get no share of an element)
and the forces are -d(sum E)/dx, against QC3D's f - gf. All values per atom (/ nalpha).
Nodes are grouped by type and by the largest |E| of their elements with a Cauchy-Born weight. Prints per group
    relative   rms difference / rms label, and the median and 99.9 % quantile of each node's |difference| / |label|
               (the latter is large where the label itself is ~0, e.g. forces of relaxed nodes)
    rounding   the rms change of the exact labels when the positions move by random amounts within the rounding of the
               stored displacements (--draws times), plus the labels' own rounding: the difference to expect if QC3D
               and the exact labels are the same function. diff / rounding ~ 1: nothing else is left to explain
and the worst nodes, with their rounding and how close a neighbour is to the potential's cutoff (gap) there. Writes
OUT.png (differences against that |E|). DATA/split.json lists the snapshots; --every: every n-th.
"""
import argparse
import json
import os
import time

import matplotlib
import numpy as np
import torch
from scipy.spatial import cKDTree

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .. import cbexact as cx, io  # noqa: E402
from ..preprocess.strain_bank import V_ATOM  # noqa: E402
from .cb_random import NX, NY, YR, POT, SHELLS, add_hist, draw_hist, energy_stress  # noqa: E402

GROUPS = ("local, no mixed element", "local, in a mixed element", "nonlocal, in a mixed element", "nonlocal, others")
XR = (0.0, 0.4)


def load_elements(mesh_dir, nl, dev):
    """
    - Load a tet element that has atleast one local/padding node 
    - convert each node's volume share (volsect) into number of atoms (volsect/V_ATOM) and discards the nonlocal nodes 
    - drops elements where all 4 nodes are nonlocal (zero total weight)
    - precomputes 1/Dm for each element so strain E can be calculated fast 
    - return (T,Dinv,w) 
    (T, Dinv, tet_w) of the elements with a Cauchy-Born weight; tet_w = volsect / V, 0 at nonlocal nodes"""
    X = io.read_static(mesh_dir)[1]["X"].astype(np.float64)
    T = np.load(os.path.join(mesh_dir, "mesh_tets.npz"))["tets"].astype(np.int64)
    w = np.load(os.path.join(mesh_dir, "mesh_volsect.npz"))["volsect"] / V_ATOM * ~nl[T]
    T, w = T[w.sum(1) > 0], w[w.sum(1) > 0]
    Dm = np.stack([X[T[:, k]] - X[T[:, 0]] for k in (1, 2, 3)], axis=2)
    return tuple(torch.tensor(v, device=dev) for v in (T, np.linalg.inv(Dm), w))


def rounding(a, rng):
    """
    make tiny random nudges to `a` that simulate file-storage rounding error 
    for each number in `a` pick a random offset between -half and +half of the smallest posisble 
    step (`np.spacing`) at the number's size and float type 
    random offsets within the rounding of the stored array a (uniform, +- half its spacing)"""
    return rng.uniform(-0.5, 0.5, a.shape) * np.spacing(np.abs(a)).astype(np.float64)


def cutoff_gap(d, el, cbx, k):
    """
    - finnd how close node k's neighbors are to the potential's cutoff radius rc 
    - check every element touching node k, compute the deformed distance to each lattice neighbor and return smallest gap |dist - rc|. 
    - a tiny gap (like 1e-7 A) means a rounding nudge can flip a neighbor across the cutoff and cause a spike in force error 
    - return NAN if node k has no CB elements
    smallest | |F R| - rc | (A) over the elements of node k and their lattice neighbours R"""
    T, Dinv, _ = el
    m = (T == k).any(1)
    if not bool(m.any()):
        return np.nan
    E = cx.element_strain(torch.tensor(d["x"], device=T.device), T[m], Dinv[m])
    C = 2 * E + torch.eye(3, dtype=E.dtype, device=E.device)
    return float((torch.einsum("ki,bij,kj->bk", cbx.R, C, cbx.R).sqrt() - cbx.eam.rc).abs().min())


def exact_labels(d, el, cbx, dx=0.0):
    """
    - compute exact node energies and forces for snapshot d (optionally nudged by dx)
    - local/padding nodes get their weighted share of each touching element's CB energy (cbexact)
    - nonlocal nodes overwirte their energy with exact atomistic EAM energy using a cKDTree neigbor search within rcut
    - forces are computed by pytorch autograd `-d/dx(total_energy)`
    - to bin the errors - find each node's largest element strain E and labels which of the 4 node groups it belongs to (local/nonlocal/mixed/non-mixed)
    (energies (n,), forces (n, 3), largest |E| of each node's elements (n,), group (n,)) of snapshot d, positions shifted by dx
    """
    T, Dinv, w = el
    dev, n = T.device, len(d["x"])
    xn = d["x"] + dx
    x = torch.tensor(xn, device=dev, requires_grad=True)
    nl = torch.tensor(d["nl"], device=dev)
    E = cx.element_strain(x, T, Dinv)
    if not bool(cbx.covered(E).all()):
        raise ValueError("a strain reaches beyond cbexact's neighbour list: raise its margin")
    W, S = energy_stress(cbx.W, E.detach())
    e = torch.zeros(n, dtype=torch.float64, device=dev).index_add(0, T.reshape(-1), (w * W[:, None]).reshape(-1))
    U = (w.sum(1) * (S * E).sum((1, 2))).sum()                                   # same x-gradient as sum(w W)
    if d["nl"].any():
        ids = np.flatnonzero(d["nl"])
        p = cKDTree(xn[ids]).sparse_distance_matrix(cKDTree(xn), cbx.eam.rc, output_type="ndarray")
        i, j = ids[p["i"]], p["j"]
        k = (i != j) & (~d["nl"][j] | (i < j))                                   # each pair once
        eam = cx.eam_energies(cbx.eam, x, torch.tensor(np.stack([i[k], j[k]], 1), device=dev), cbx.e_ref)[0]
        U = U + eam[nl].sum()                                                    # the other nodes' sums are incomplete
        e[nl] = eam[nl].detach()
    f = -torch.autograd.grad(U, x)[0]
    en = torch.linalg.matrix_norm(E.detach())[:, None].expand(-1, 4).reshape(-1)
    emax = torch.zeros(n, dtype=torch.float64, device=dev).scatter_reduce(0, T.reshape(-1), en, "amax")
    in_mixed = torch.zeros(n, dtype=torch.bool, device=dev)
    in_mixed[T[nl[T].any(1)].reshape(-1)] = True
    return e, f, emax, torch.where(nl, 3 - in_mixed.long(), in_mixed.long())


def run(data_dir, part, every, out, potential, device, draws=3, root=None):
    root, ns = io.raw_root(root), len(SHELLS) - 1
    cbx = cx.CBExact(cx.EAM(potential, device), margin=1.5, device=device)
    with open(os.path.join(data_dir, "split.json")) as fh:
        meshes = json.load(fh)[part]
    jobs = [(m, s[0]) for m in sorted(meshes) for s in meshes[m]["snapshots"]][::every]
    st = torch.zeros(7, 4 * ns, dtype=torch.float64, device=device)      # count; sums of E^2, dE^2, rounding^2; same for F
    rel = torch.zeros(2, 4 * ns, NY, dtype=torch.float64, device=device) # histograms of log10 |dE| / |E|, |dF| / |F|
    top = torch.zeros(2, 4 * ns, dtype=torch.float64, device=device)     # largest |dE|, |dF|
    H = torch.zeros(2, 2, NX, NY, dtype=torch.float64, device=device)
    rng0 = np.random.default_rng(0)
    edges, worst, mesh, rng, t0 = torch.tensor(SHELLS[1:-1], dtype=torch.float64, device=device), [], None, rng0, time.time()
    for c, (m, name) in enumerate(jobs):
        d = io.load_snapshot(os.path.join(root, m, name))
        if m != mesh:
            mesh, el = m, load_elements(os.path.join(root, m), d["nl"], device)
        e, f, emax, g = exact_labels(d, el, cbx)
        na = torch.tensor(d["nalpha"], device=device)
        eq, fq = torch.tensor(d["e"], device=device) / na, torch.tensor(d["f"] - d["gf"], device=device) / na[:, None]
        dE, dF = (e / na - eq).abs(), torch.linalg.norm(f / na[:, None] - fq, dim=1)
        b = g * ns + torch.bucketize(emax, edges, right=True)
        raw = io.read_bin(os.path.join(root, m, name))[1]
        rE = torch.tensor(np.spacing(np.abs(raw["energy"])).astype(np.float64) ** 2 / 12, device=device) / na ** 2
        rF = torch.tensor((np.spacing(np.abs(raw["f"])).astype(np.float64) ** 2 / 12).sum(1), device=device) / na ** 2
        for _ in range(draws):
            e2, f2, _, _ = exact_labels(d, el, cbx, rounding(raw["u"], rng))
            rE = rE + ((e2 - e) / na) ** 2 / draws
            rF = rF + ((f2 - f) ** 2).sum(1) / na ** 2 / draws
        F2 = (fq ** 2).sum(1)
        for r, v in enumerate((torch.ones_like(dE), eq ** 2, dE ** 2, rE, F2, dF ** 2, rF)):
            st[r].index_add_(0, b, v)
        for r, v in enumerate((dE / eq.abs().clamp(min=1e-15), dF / F2.sqrt().clamp(min=1e-15))):
            j = ((torch.log10(v.clamp(min=1e-30)) - YR[0]) / (YR[1] - YR[0]) * NY).long().clamp(0, NY - 1)
            rel[r] += torch.bincount(b * NY + j, minlength=4 * ns * NY).view(-1, NY)
        for r, v in enumerate((dE, dF)):
            top[r] = top[r].scatter_reduce(0, b, v, "amax")
            add_hist(H[r], emax, XR, v, (g == 1).double() + (g == 2).double())
            k = int(v.argmax())
            worst.append((r, float(v[k]), f"{m}/{name} node {k}: {GROUPS[int(g[k])]}, |E| {float(emax[k]):.3f}, "
                                          f"nalpha {float(na[k]):.3g}, bc_mask {d['bc_mask'][k]}; rounding {float((rE, rF)[r][k]) ** 0.5:.1e}, "
                                          f"cutoff gap {cutoff_gap(d, el, cbx, k):.1e} A"))
        if (c + 1) % 20 == 0:
            print(f"  {c + 1}/{len(jobs)} snapshots, about {(time.time() - t0) / (c + 1) * (len(jobs) - c - 1) / 60:.0f} min left", flush=True)
    st, top, H, rel = (v.cpu().numpy() for v in (st, top, H, rel))
    yb = 10 ** (YR[0] + (np.arange(NY) + 0.5) * (YR[1] - YR[0]) / NY)
    print(f"{part}: {len(jobs)} snapshots of {len({m for m, _ in jobs})} meshes; per atom, eV and eV/A")
    for q, lab in enumerate(("ENERGY", "FORCE")):
        print(f"{lab}\n  {'largest |E|':12s}{'nodes':>12s}  {'label rms':>9s} {'diff rms':>9s} {'diff max':>9s}  {'relative':>9s} "
              f"{'median':>9s} {'99.9 %':>9s}  {'rounding':>9s} {'diff/rounding':>13s}")
        for r in np.flatnonzero(st[0]):
            if r % ns == 0 or not st[0, r - r % ns:r].any():
                print(GROUPS[r // ns])
            L, D, R = np.sqrt(st[1 + 3 * q:4 + 3 * q, r] / st[0, r])
            med, hi = (yb[np.searchsorted(np.cumsum(rel[q, r]), p * st[0, r])] for p in (0.5, 0.999))
            print(f"  {SHELLS[r % ns]:4.2f}-{SHELLS[r % ns + 1]:<7.2f}{int(st[0, r]):12,d}  {L:9.2e} {D:9.2e} {top[q, r]:9.2e}  "
                  f"{D / max(L, 1e-300):9.2e} {med:9.2e} {hi:9.2e}  {R:9.2e} {D / max(R, 1e-300):13.2f}")
    for r, lab in enumerate(("energy", "force")):
        print(f"worst {lab} difference of a snapshot:")
        for _, v, text in sorted((w for w in worst if w[0] == r), reverse=True)[:5]:
            print(f"  {v:.2e}  {text}")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), layout="constrained")
    for r, (ax, lab) in enumerate(zip(axes, ("|E QC3D - E exact| (eV/atom)", "|F QC3D - F exact| (eV/$\\AA$ per atom)"))):
        im = draw_hist(ax, H[r], XR, 0.0, 1.0, "cividis")
        ax.set_xlabel("largest |E| of the node's elements")
        ax.set_ylabel(lab)
    fig.colorbar(im, ax=axes, label="share of nodes in a mixed element")
    fig.savefig(f"{out}.png", dpi=200)
    return st, top


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir")
    ap.add_argument("--part", default="train")
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--draws", type=int, default=3, help="random roundings per snapshot")
    ap.add_argument("--potential", default=POT)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="qc3d_labels")
    a = ap.parse_args()
    run(a.data_dir, a.part, a.every, a.out, a.potential, a.device, a.draws)