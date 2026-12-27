"""Cauchy-Born MLP against the exact W, on random strains (uniform in a 6-D box) or on QC3D's own strains (--bank).

    python -m qcsurrogate.diagnostic.cb_random RUN/stage1.pt [...] [--n 1000000] [--box 0.15] [--out cb_random]
    python -m qcsurrogate.diagnostic.cb_random RUN/stage1.pt [...] --bank DATA/strain_bank_train.npz [--stride 1] [--out cb_bank]

Strains: each of E11, E22, E33, E23, E13, E12 uniform in [-box, box] (tensor shears), seeded; kept if C = 2E + I
is positive definite and the exact energy's neighbour list covers them (cbexact.CBExact.covered). For every
checkpoint (the cb.* weights of an ef_train / ef_cbpretrain stage1.pt; width, depth and form read from it):
energy error dW = W_mlp - W_exact (eV/atom) and stress error |dS| = |S_mlp - S_exact| (Frobenius, eV/atom).
Figures OUT_<name>_dW.png, _dS.png (absolute errors) and _dW_rel.png, _dS_rel.png (relative: |dW| / |W|,
|dS| / |S|): one panel per component, a 2-D histogram of the error (log axis) against that component, each cell
coloured by the mean |E| (Frobenius) of its strains, empty cells blank. OUT_<name>_detF.png: the relative errors
against det F, each cell coloured by the share of its strains past the EAM table's end (rhobar > rho_max, where the
embedding function is extrapolated linearly).
Plotting runs in --plot-workers separate processes (from the saved .npz) while the GPU evaluates the next model. The cube symmetry of harmonic+sym makes the panels
E11 / E22 / E33 alike, and E23 / E13 / E12 alike. Also OUT_<name>.npz (strains, errors) for other plots.
--bank: every --stride-th strain of the bank, streamed. The reference is still the exact Cauchy-Born W: QC3D stores
energies per node, not per element. For local elements the two agree; a mixed element's own QC3D contribution is not
measured here. Same figures, from histograms summed on the GPU (each kept strain counts once); OUT_<name>_hist.npz holds
them. The table per |E| shell, local and mixed apart, weights each strain by 1 / q: QC3D's natural distribution.
<name>: the checkpoint's directories below runs/, joined by _ (runs/s1loss/lam50/stage1/stage1.pt -> s1loss_lam50_stage1).
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import torch

from .. import cbexact as cx
from ..model.cb import FORMS, CBLocal

COMP = ("E11", "E22", "E33", "E23", "E13", "E12")
IJ = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
LABEL = {"dW": "|dW| (eV/atom)", "dS": "|dS| (eV/atom)", "dW_rel": "|dW| / |W|", "dS_rel": "|dS| / |S|"}
SHELLS = (0.0, 0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.25, 0.3, 9.0)            # |E| shells of the --bank table
NX, NY, YR, DETF = 200, 400, (-12.0, 4.0), (0.5, 1.7)                       # --bank histograms: bins, log10 error, det F
POT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "raw", "Al-LEA.eam.alloy")


def run_name(path):
    """a file-name label for a checkpoint: its directories below the last 'runs' (else the last two), joined by _"""
    parts = os.path.normpath(os.path.abspath(path)).split(os.sep)[:-1]
    if "runs" in parts:
        parts = parts[len(parts) - parts[::-1].index("runs"):]
    else:
        parts = parts[-2:]
    return "_".join(parts)


def random_strains(n, box, seed, dev):
    c = (torch.rand(n, 6, dtype=torch.float64, generator=torch.Generator().manual_seed(seed)) * 2 - 1) * box
    E = torch.zeros(n, 3, 3, dtype=torch.float64)
    for k, (i, j) in enumerate(IJ):
        E[:, i, j] = E[:, j, i] = c[:, k]
    return E.to(dev)


def load_cb(path, dev):
    """the CBLocal of a checkpoint (keys cb.*), built with the width, depth and form stored in it"""
    sd = {k[3:]: v for k, v in torch.load(path, map_location="cpu", weights_only=False)["model"].items() if k.startswith("cb.")}
    form = FORMS[int(sd["form_id"])] if int(sd["form_id"]) < len(FORMS) else None
    if form is None:
        raise ValueError(f"{path}: cb form id {int(sd['form_id'])} is not one of {FORMS}")
    depth = sum(1 for k in sd if k.startswith("net.net.") and k.endswith(".weight")) - 1
    cb = CBLocal(sd["net.net.0.weight"].shape[0], form, depth=depth)
    cb.load_state_dict(sd)
    return cb.to(dev).eval()


def energy_stress(Wfun, E, chunk=50000):
    """W (m,) and symmetrized dW/dE (m, 3, 3), float64, in chunks"""
    Ws, Ss = [], []
    for i in range(0, len(E), chunk):
        e = E[i:i + chunk].clone().requires_grad_(True)
        W = Wfun(e).double()
        g = torch.autograd.grad(W.sum(), e)[0]
        Ws.append(W.detach())
        Ss.append((0.5 * (g + g.transpose(1, 2))).detach())
    return torch.cat(Ws), torch.cat(Ss)


def draw(ax, xb, yb, n, s, vmin, vmax, cmap="viridis"):
    """cells of a 2-D histogram (counts n, sums s of the colour variable) coloured by the mean s / n; returns the mesh"""
    im = ax.pcolormesh(xb, 10.0 ** yb, np.where(n > 0, s / np.maximum(n, 1), np.nan).T, cmap=cmap,
                       vmin=vmin, vmax=vmax, rasterized=True)
    ax.set_yscale("log")
    return im


def panel(ax, x, err, col, vmin, vmax, nbins=200, cmap="viridis"):
    """2-D histogram of log10 err against x, cells coloured by the mean of col; returns the mesh"""
    ly = np.log10(np.maximum(err, 1e-12))
    xb = np.linspace(x.min(), x.max(), nbins + 1)
    yb = np.linspace(np.floor(np.percentile(ly, 0.1)), np.ceil(ly.max()), nbins + 1)
    n, _, _ = np.histogram2d(x, ly, [xb, yb])
    s, _, _ = np.histogram2d(x, ly, [xb, yb], weights=col)
    return draw(ax, xb, yb, n, s, vmin, vmax, cmap)


def figure(paint, ylabel, path):
    """one panel per component, drawn by paint(ax, k): error against component k, cells coloured by mean |E|"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.8), sharey=True, constrained_layout=True)
    for k, ax in enumerate(axes.flat):
        im = paint(ax, k)
        ax.set_xlabel(COMP[k])
        if k % 3 == 0:
            ax.set_ylabel(ylabel)
    fig.colorbar(im, ax=axes, label="mean |E| in cell (Frobenius)", shrink=0.8)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def figure_detF(paint, path):
    """relative errors against det F, cells coloured by the share past rho_max"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)
    for ax, key in zip(axes, ("dW_rel", "dS_rel")):
        im = paint(ax, key)
        ax.set_xlabel("det F")
        ax.set_ylabel(LABEL[key])
    fig.colorbar(im, ax=axes, label="share past rho_max in cell", shrink=0.9)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_model(npz, prefix):
    """the figures of one model from its saved arrays (runs in a worker process)"""
    z = np.load(npz)
    c, en = z["components"], z["E_norm"]
    for key, lab in LABEL.items():
        err = z[key]
        figure(lambda ax, k: panel(ax, c[:, k], err, en, float(en.min()), float(en.max())), lab, f"{prefix}_{key}.png")
    past = z["past_rhomax"].astype(float)
    figure_detF(lambda ax, key: panel(ax, z["detF"], z[key], past, 0.0, 1.0, cmap="cividis"), f"{prefix}_detF.png")
    return prefix


def usable(cbx, E):
    """True where every principal stretch of E exceeds rc / rmax: a deformation, with all its neighbours in cbx's list.
    By the leading minors of C - (rc / rmax)^2 I, so it runs on the GPU"""
    A = 2 * E + (1 - (cbx.eam.rc / cbx.rmax) ** 2) * torch.eye(3, dtype=E.dtype, device=E.device)
    return (A[:, 0, 0] > 0) & (A[:, 0, 0] * A[:, 1, 1] - A[:, 0, 1] ** 2 > 0) & (torch.linalg.det(A) > 0)


def add_hist(H, x, xr, err, col):
    """add strains to H (2, NX, NY): counts and sums of col, on NX bins of x over xr and NY bins of log10 err over YR"""
    i = ((x - xr[0]) / (xr[1] - xr[0]) * NX).long().clamp(0, NX - 1)
    j = ((torch.log10(err.clamp(min=1e-30)) - YR[0]) / (YR[1] - YR[0]) * NY).long().clamp(0, NY - 1)
    ij = i * NY + j
    H[0] += torch.bincount(ij, minlength=NX * NY).view(NX, NY)
    H[1] += torch.bincount(ij, weights=col, minlength=NX * NY).view(NX, NY)


def draw_hist(ax, H, xr, vmin, vmax, cmap="viridis"):
    """draw H cropped to its occupied x bins and, as panel does, from the 0.1 % quantile of the error up"""
    ny, ix = H[0].sum(0), np.flatnonzero(H[0].sum(1))
    lo, hi = np.searchsorted(np.cumsum(ny), 1e-3 * ny.sum()), np.flatnonzero(ny)[-1] + 1
    xb, yb = np.linspace(*xr, NX + 1), np.linspace(*YR, NY + 1)
    a, b = ix[0], ix[-1] + 1
    return draw(ax, xb[a:b + 1], yb[lo:hi + 1], H[0, a:b, lo:hi], H[1, a:b, lo:hi], vmin, vmax, cmap)


def run_bank(a, names, cbx, dev, chunk=500000):
    """every model on the strains of the bank a.bank: summed histograms and shell statistics, then figures and tables"""
    with np.load(a.bank) as z:
        Ec, q, mixed = (z[k][::a.stride] for k in ("E", "q", "mixed"))
    n = len(Ec)
    xr = [(float(Ec[:, k].min()), float(Ec[:, k].max())) for k in range(6)]
    cbs = [load_cb(p, dev) for p in a.ckpt]
    Hc = torch.zeros(len(cbs), 4, 6, 2, NX, NY, dtype=torch.float64, device=dev)          # model, error, component
    Hd = torch.zeros(len(cbs), 2, 2, NX, NY, dtype=torch.float64, device=dev)             # against det F
    G = 2 * (len(SHELLS) - 1)                                                             # local shells, mixed shells
    st = torch.zeros(len(cbs), 6, G, dtype=torch.float64, device=dev)       # count; 1/q sums of 1, dW^2, dS^2, W^2, S^2
    worst = torch.zeros(len(cbs), G, dtype=torch.float64, device=dev)
    edges = torch.tensor(SHELLS[1:-1], dtype=torch.float64, device=dev)
    en_r, n_past, n_drop, t0 = [np.inf, 0.0], 0, 0, time.time()
    for b, i in enumerate(range(0, n, chunk)):
        c = torch.from_numpy(Ec[i:i + chunk]).to(dev).double()
        w = 1 / torch.from_numpy(q[i:i + chunk]).to(dev).double()
        mx = torch.from_numpy(mixed[i:i + chunk]).to(dev)
        E = c[:, [0, 5, 4, 5, 1, 3, 4, 3, 2]].view(-1, 3, 3)                              # 11 22 33 23 13 12 -> tensor
        ok = usable(cbx, E)
        n_drop += int((~ok).sum())
        c, w, mx, E = c[ok], w[ok], mx[ok], E[ok]
        Wx, Sx = energy_stress(cbx.W, E)
        en, Sn = torch.linalg.matrix_norm(E), torch.linalg.matrix_norm(Sx)
        detF = torch.sqrt(torch.linalg.det(2 * E + torch.eye(3, dtype=E.dtype, device=dev)))
        past = (cbx.rhobar(E) > cbx.eam.rhomax).double()
        n_past += int(past.sum())
        en_r = [min(en_r[0], float(en.min())), max(en_r[1], float(en.max()))]
        g = torch.bucketize(en, edges, right=True) + mx.long() * (G // 2)
        for m, cb in enumerate(cbs):
            Wm, Sm = energy_stress(cb.energy, E)
            dW, dS = (Wm - Wx).abs(), torch.linalg.matrix_norm(Sm - Sx)
            errs = (dW, dS, dW / Wx.abs().clamp(min=1e-12), dS / Sn.clamp(min=1e-12))     # in LABEL's order
            for e, err in enumerate(errs):
                for k in range(6):
                    add_hist(Hc[m, e, k], c[:, k], xr[k], err, en)
            for e in (0, 1):
                add_hist(Hd[m, e], detF, DETF, errs[2 + e], past)
            for r, v in enumerate((None, w, w * dW ** 2, w * dS ** 2, w * Wx ** 2, w * Sn ** 2)):
                st[m, r] += torch.bincount(g, weights=v, minlength=G)
            worst[m] = worst[m].scatter_reduce(0, g, dS, "amax")
        if b % 20 == 0:
            done = min(i + chunk, n)
            print(f"  {done:,}/{n:,} strains, {time.time() - t0:.0f} s, about {(time.time() - t0) * (n - done) / done / 60:.0f} "
                  f"min left", flush=True)
    print(f"{n:,} strains of {a.bank}: {n_drop} dropped (not a deformation or beyond the neighbour list), {n_past:,} past "
          f"rho_max; |E| {en_r[0]:.3g} to {en_r[1]:.3g}", flush=True)
    Hc, Hd, st, worst = (t.cpu().numpy() for t in (Hc, Hd, st, worst))
    for m, name in enumerate(names):
        prefix = f"{a.out}_{name}"
        np.savez_compressed(f"{prefix}_hist.npz", components=Hc[m], detF=Hd[m], x_range=xr, detF_range=DETF, log10_err_range=YR,
                            shells=SHELLS, stats=st[m], worst_dS=worst[m])
        for e, (key, lab) in enumerate(LABEL.items()):
            figure(lambda ax, k: draw_hist(ax, Hc[m, e, k], xr[k], *en_r), lab, f"{prefix}_{key}.png")
        figure_detF(lambda ax, key: draw_hist(ax, Hd[m, int(key == "dS_rel")], DETF, 0.0, 1.0, "cividis"), f"{prefix}_detF.png")
        cnt, N, sW, sS, W2, S2 = st[m]
        print(f"{name} ({cbs[m].form}, width {cbs[m].net.net[0].out_features}); rms errors, and each row's share of all "
              f"QC3D strains and of the summed squared error\n         |E|            strains  of all      dW rms   dS rms  "
              f"dW rel   dS rel   dS max   of dW^2  of dS^2")
        for r in np.flatnonzero(cnt):
            lo, hi = SHELLS[r % (G // 2)], SHELLS[r % (G // 2) + 1]
            print(f"  {'mixed' if r >= G // 2 else 'local'}  {lo:4.2f}-{hi:<5.2f}{int(cnt[r]):13,d}  {N[r] / N.sum():8.2e}  "
                  f"{np.sqrt(sW[r] / N[r]):.2e} {np.sqrt(sS[r] / N[r]):.2e} {np.sqrt(sW[r] / W2[r]):.2e} "
                  f"{np.sqrt(sS[r] / S2[r]):.2e} {worst[m, r]:.2e} {sW[r] / sW.sum():7.1%} {sS[r] / sS.sum():7.1%}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt", nargs="+")
    ap.add_argument("--n", type=int, default=1000000)
    ap.add_argument("--box", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--potential", default=POT)
    ap.add_argument("--bank", help="strain_bank_<part>.npz: QC3D's strains instead of random ones")
    ap.add_argument("--stride", type=int, default=1, help="--bank: use every stride-th strain")
    ap.add_argument("--out", help="prefix of the output files (default cb_random, or cb_bank with --bank)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--plot-workers", type=int, default=4, help="processes drawing figures (0: draw in this process)")
    a = ap.parse_args()
    a.out = a.out or ("cb_bank" if a.bank else "cb_random")
    names = [run_name(p) for p in a.ckpt]
    if len(set(names)) < len(names):
        raise SystemExit(f"two checkpoints get the same name: {names}")
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    cbx = cx.CBExact(cx.EAM(a.potential, dev), device=dev)
    if a.bank:
        return run_bank(a, names, cbx, dev)
    E = random_strains(a.n, a.box, a.seed, dev)
    E = E[usable(cbx, E)]
    print(f"{a.n} strains in [-{a.box}, {a.box}]^6: {len(E)} kept ({a.n - len(E)} not a deformation or beyond the "
          f"neighbour list)", flush=True)
    Wx, Sx = energy_stress(cbx.W, E)
    c = torch.stack([E[:, i, j] for i, j in IJ], 1).cpu().numpy()
    en = torch.linalg.matrix_norm(E).cpu().numpy()
    W_abs, S_abs = Wx.abs().cpu().numpy(), torch.linalg.matrix_norm(Sx).cpu().numpy()
    detF = torch.sqrt(torch.linalg.det(2 * E + torch.eye(3, dtype=E.dtype, device=E.device))).cpu().numpy()
    past = (cbx.rhobar(E) > cbx.eam.rhomax).cpu().numpy()
    print(f"  {past.mean():.1%} of the strains past rho_max (det F {detF[past].max() if past.any() else float('nan'):.3f} "
          f"at most there)", flush=True)
    pool = ProcessPoolExecutor(a.plot_workers, mp_context=get_context("spawn")) if a.plot_workers else None
    jobs = []
    for path, name in zip(a.ckpt, names):
        cb = load_cb(path, dev)
        Wm, Sm = energy_stress(cb.energy, E)
        dW = (Wm - Wx).abs().cpu().numpy()
        dS = torch.linalg.matrix_norm(Sm - Sx).cpu().numpy()
        npz, prefix = f"{a.out}_{name}.npz", f"{a.out}_{name}"
        np.savez(npz, components=c, E_norm=en, dW=dW, dS=dS, W=W_abs, S=S_abs, detF=detF, past_rhomax=past,
                 dW_rel=dW / np.maximum(W_abs, 1e-12), dS_rel=dS / np.maximum(S_abs, 1e-12))
        jobs.append(pool.submit(plot_model, npz, prefix) if pool else plot_model(npz, prefix))
        for lo, hi in ((0, 0.15), (0.15, 0.25), (0.25, 9)):
            m = (en >= lo) & (en < hi)
            print(f"  {name} ({cb.form}, width {cb.net.net[0].out_features}): |E| {lo:g}-{hi:g}: {m.sum()} strains, "
                  f"dW rms {np.sqrt((dW[m] ** 2).mean()):.2e}, dS rms {np.sqrt((dS[m] ** 2).mean()):.2e}; relative "
                  f"dW {np.sqrt((dW[m] ** 2).sum() / (W_abs[m] ** 2).sum()):.2e}, dS "
                  f"{np.sqrt((dS[m] ** 2).sum() / (S_abs[m] ** 2).sum()):.2e}", flush=True)
        for nm, sel in (("det F > 1, below rho_max", (detF > 1) & ~past), ("det F < 1, below rho_max", (detF < 1) & ~past),
                        ("past rho_max", past)):
            if sel.any():
                print(f"    {nm:28s} {sel.sum():7d} strains: relative dW {np.sqrt((dW[sel] ** 2).sum() / (W_abs[sel] ** 2).sum()):.2e}, "
                      f"dS {np.sqrt((dS[sel] ** 2).sum() / (S_abs[sel] ** 2).sum()):.2e}", flush=True)
    if pool:
        for j in jobs:
            print(f"  figures written: {j.result()}_dW, _dS, _dW_rel, _dS_rel, _detF .png", flush=True)
        pool.shutdown()


if __name__ == "__main__":
    main()
