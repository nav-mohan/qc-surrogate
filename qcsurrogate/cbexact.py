"""
This is used to generate exact Strain-Energy-Density and Stress for a configuraiton
on-the-fly generated exact datasets will be used for "anchoring" and supplement the existing data 
QC3D data doesnt give per-element energy,strain. it gives only per-node. but i'm trying to train an MLP on the tetrahedral 
elements. and i cant convert per-node data back into per-element data (70K equations, 300K equations). 
Its also used to "fill in the gaps" in our dataset. I plan to use a kernel-density-estimation for sampling by strain. 
Its also used as a diagnostic script to check accuracy of the MLP 

rho,rhobar are electron density
rho(rij) is the electron-density contribution of atom-j to atom-i (just a pair of atoms) 
rhobar is the electron-desntiy contribution summed over a neighrborhood around an atom
the EAM parameter file is parametrised only upto a rhomax
beyond rhomax F is extrapolated beyond rhobar using the same spline as the OpenKIM model-driver 
WARNING: F is overloaded 
    F is the embedding-function of the EAM method in class EAM
    F is also the deformation-gradient in class CBExact

Exact energies of QC3D's material model: the EAM potential (setfl file, LAMMPS splines) and its
Cauchy-Born energy per atom. Both reproduce QC3D to ~1e-8 eV/atom (checked in the old ef_cbexact,
ef_nlgen, ef_relax; repo tag pre-cleanup).

    eam = EAM("Al-LEA.eam.alloy");  cbx = CBExact(eam, a0=4.0318)
    cbx.W(E)                      Cauchy-Born energy (eV/atom) of Green-Lagrange strains E (m, 3, 3)
    eam_energies(eam, x, pairs)   per-atom EAM energies of atoms x (nonlocal atoms in QC3D)

QC3D's KIM driver (like LAMMPS) extrapolates the embedding function F linearly beyond the end of
its table, rho_max: that is the only behaviour here (the old 'clamp' option reproduced a bug).
"""
import math

import numpy as np
import torch


def lammps_spline(f):
    """coefficients (n, 4) [c3, c4, c5, c6] of LAMMPS PairEAM::interpolate for samples f (n,):
    on segment m at fraction p, value ((c3 p + c4) p + c5) p + c6"""
    f = np.asarray(f, np.float64)
    n = len(f)
    c5 = np.empty(n)
    c5[0], c5[1] = f[1] - f[0], 0.5 * (f[2] - f[0])
    c5[n - 2], c5[n - 1] = 0.5 * (f[n - 1] - f[n - 3]), f[n - 1] - f[n - 2]
    m = np.arange(2, n - 2)
    c5[m] = ((f[m - 2] - f[m + 2]) + 8.0 * (f[m + 1] - f[m - 1])) / 12.0
    c4, c3 = np.zeros(n), np.zeros(n)
    m = np.arange(n - 1)
    c4[m] = 3.0 * (f[m + 1] - f[m]) - 2.0 * c5[m] - c5[m + 1]
    c3[m] = c5[m] + c5[m + 1] - 2.0 * (f[m + 1] - f[m])
    return np.stack([c3, c4, c5, f], 1)


def spline_eval(coef, x, dx):
    """
    evaluate the precomputed LAMMPS cubicspline at a torch-tensor of positions x given unifrom sampling dx starting at 0 
    the spline at x (tensor) for samples spaced dx from 0; beyond the last point: its value (LAMMPS)"""
    m = torch.clamp((x / dx).floor().long(), 0, coef.shape[0] - 2) # find the segment index 
    p = torch.clamp(x / dx - m.to(x.dtype), max=1.0) # find the local-fraction p inside that segment 
    c = coef[m]
    return ((c[..., 0] * p + c[..., 1]) * p + c[..., 2]) * p + c[..., 3]


class EAM:
    """single-element setfl (eam/alloy) file: F(rhobar), rho(r), phi(r) = (r phi)(r) / r"""

    def __init__(self, path, device="cpu"):
        with open(path) as fh:
            lines = fh.read().splitlines()
        if int(lines[3].split()[0]) != 1:
            raise ValueError(f"{path}: only single-element setfl files")
        h = lines[4].split()
        self.nrho, self.drho, self.nr, self.dr, self.rc = int(h[0]), float(h[1]), int(h[2]), float(h[3]), float(h[4])
        v = np.array(" ".join(lines[6:]).replace("D", "E").replace("d", "e").split(), np.float64)
        need = self.nrho + 2 * self.nr
        if len(v) < need:
            raise ValueError(f"{path}: {len(v)} table values, expected {need}")
        if (self.nr - 1) * self.dr < self.rc - 1e-9:
            raise ValueError(f"{path}: r tables end before rc")
        tabs = {"F": v[:self.nrho], "rho": v[self.nrho:self.nrho + self.nr], "rphi": v[self.nrho + self.nr:need]}
        self.coef = {k: torch.tensor(lammps_spline(t), device=device) for k, t in tabs.items()}
        self.rhomax = (self.nrho - 1) * self.drho
        c3, c4, c5, c6 = self.coef["F"][-2].tolist()            # last segment at p = 1: value and slope
        self.F_end, self.dF_end = c3 + c4 + c5 + c6, (3 * c3 + 2 * c4 + c5) / self.drho

    def F(self, rhobar):
        lin = self.F_end + self.dF_end * (rhobar - self.rhomax)
        return torch.where(rhobar > self.rhomax, lin, spline_eval(self.coef["F"], rhobar, self.drho))

    def rho(self, r):
        return spline_eval(self.coef["rho"], r, self.dr)

    def phi(self, r):
        return spline_eval(self.coef["rphi"], r, self.dr) / r


class CBExact:
    """W(E) = E1(2E + I) - E1(I) (eV/atom): energy of an atom of the perfect FCC lattice (cube axes = x, y, z)
    deformed homogeneously, minus the undeformed one; batched and differentiable in E"""

    def __init__(self, eam, a0=4.0318, margin=1.4, device="cpu"):
        """neighbour vectors up to margin * rc: exact for strains whose smallest principal stretch is > 1 / margin"""
        self.eam, self.a0, self.rmax = eam, a0, eam.rc * margin
        k = int(math.ceil(self.rmax / a0)) + 1
        g = np.arange(-k, k + 1)
        cells = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
        basis = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
        R = (cells[:, None, :] + basis[None]).reshape(-1, 3) * a0
        d = np.linalg.norm(R, axis=1)
        self.R = torch.tensor(R[(d > 1e-9) & (d < self.rmax)], device=device)
        self.e_ref = float(self.E1(torch.eye(3, dtype=torch.float64, device=device)[None])[0])

    def _sums(self, C):
        """(rhobar, sum of phi) of the central atom for right Cauchy-Green tensors C: |F R|^2 = R^T C R"""
        r = torch.sqrt(torch.clamp(torch.einsum("ki,bij,kj->bk", self.R, C, self.R), min=1e-12))
        inside = r < self.eam.rc
        rs = torch.where(inside, r, torch.full_like(r, 0.5 * self.eam.rc))           # safe value outside rc
        return (torch.where(inside, self.eam.rho(rs), torch.zeros_like(r)).sum(1),
                torch.where(inside, self.eam.phi(rs), torch.zeros_like(r)).sum(1))

    def E1(self, C, chunk=20000):
        """energy of the central atom (eV) for right Cauchy-Green tensors C (m, 3, 3)"""
        out = []
        for i in range(0, len(C), chunk):
            rho, phi = self._sums(C[i:i + chunk])
            out.append(self.eam.F(rho) + 0.5 * phi)
        return torch.cat(out)

    def rhobar(self, E, chunk=20000):
        """electron density at the atoms of the lattice strained by E (m, 3, 3); > eam.rhomax: F extrapolated"""
        I = torch.eye(3, dtype=E.dtype, device=E.device)
        return torch.cat([self._sums(2.0 * E[i:i + chunk] + I)[0] for i in range(0, len(E), chunk)])

    def W(self, E):
        return self.E1(2.0 * E + torch.eye(3, dtype=E.dtype, device=E.device)) - self.e_ref

    def elastic(self):
        """reference stress S0 = dW/dE (3, 3) and elastic constants C = d2W/dE2 (3, 3, 3, 3) at E = 0, eV/atom"""
        def f(e9):
            E = e9.view(1, 3, 3)
            return self.W(0.5 * (E + E.transpose(1, 2)))[0]
        z = torch.zeros(9, dtype=torch.float64, device=self.R.device)
        S0 = torch.autograd.functional.jacobian(f, z).view(3, 3)
        return S0, torch.autograd.functional.hessian(f, z).view(3, 3, 3, 3)

    def covered(self, E):
        """True where the neighbour list reaches every neighbour within rc (smallest stretch * rmax > rc);
        eigenvalues on the CPU (the batched CUDA solver can ask for huge workspaces)"""
        C = (2.0 * E.detach() + torch.eye(3, dtype=E.dtype, device=E.device)).double().cpu()
        lam = torch.cat([torch.linalg.eigvalsh(C[i:i + 10 ** 6])[:, 0] for i in range(0, len(C), 10 ** 6)])
        return (torch.sqrt(torch.clamp(lam, min=0)) * self.rmax > self.eam.rc).to(E.device)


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


def element_strain(x, T, Dinv):
    """Green-Lagrange strains (m, 3, 3) of tetrahedra T (m, 4) at positions x: F = [x1-x0, x2-x0, x3-x0] Dm^-1"""
    xe = x[T.long()]                                   # int32 indices fail on older PyTorch (1.13)
    F = (xe[:, 1:] - xe[:, :1]).transpose(1, 2) @ Dinv
    return 0.5 * (F.transpose(1, 2) @ F - torch.eye(3, dtype=x.dtype, device=x.device))


def eam_energies(eam, x, pairs, e_ref=0.0):
    """per-atom EAM energies F(rhobar_i) + 1/2 sum_j phi(r_ij) - e_ref of atoms x (n, 3) over unordered pairs
    (P, 2) (each pair once; pairs with r >= rc contribute nothing); returns (energies (n,), rhobar (n,))"""
    i, j = pairs[:, 0], pairs[:, 1]
    r = torch.linalg.norm(x[j] - x[i], dim=1)
    inside = r < eam.rc
    rs = torch.where(inside, r, torch.full_like(r, 0.5 * eam.rc))
    rho = torch.where(inside, eam.rho(rs), torch.zeros_like(r))
    phi = torch.where(inside, eam.phi(rs), torch.zeros_like(r))
    z = torch.zeros(len(x), dtype=x.dtype, device=x.device)
    rhobar = z.index_add(0, i, rho).index_add(0, j, rho)
    pair = z.index_add(0, i, 0.5 * phi).index_add(0, j, 0.5 * phi)
    return eam.F(rhobar) + pair - e_ref, rhobar
