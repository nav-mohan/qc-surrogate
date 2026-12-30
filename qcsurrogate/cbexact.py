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
the EAM parameter file is parametrised only upto a rhobar_max
beyond rhobar_max F is extrapolated beyond rhobar using the same spline as the OpenKIM model-driver 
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
    """
    f: set of tabulated values of some function f at uniformly spaced points f_0, f_1, f_2, ... f_{n-1}
    for every interval between 2 neighboring points f_i, f_{i+1} it creates a whole new cubic polynomial 
    but the polynomial is expressed as a function of a "local coordinate" p i.e f(p) where local refers to local within each interval f_i to f_{i+1}
    p = 0,1 for this interval and f(p = 0) = f_i and f(p = 1) = f_{i+1}
    f(p) = c_3*p^3 + c_4*p^2 + c_5*p + c_6
    return: piecewise cubic Hermite interpolation around each point f_i, using the same finite-difference techniques as LAMMPS 
    coefficients (n, 4) [c3, c4, c5, c6] of LAMMPS PairEAM::interpolate for samples f (n,):
    on segment m at fraction p, value ((c3 p + c4) p + c5) p + c6"""
    f = np.asarray(f, np.float64)
    N = len(f)
    
# first evaluate c5 - coefficient of linear term c5*p
# c5 is just the slope at the endpoints of the interval (first-derivative w.r.t local-p, not global-x)
# eg: for the ith interval, f'(p=0) = c5[i] and f'(p=1) = c5[i+1]
# derivative at first 2 and last 2 endpoints are just forward/backward/centered difference
    c5 = np.empty(N) 
    c5[0] = f[1] - f[0] # forward difference 
    c5[1] = 0.5 * (f[2] - f[0]) # centered difference
    c5[N - 1] = f[N - 1] - f[N - 2] # backward difference 
    c5[N - 2] = 0.5 * (f[N - 1] - f[N - 3]) # centered difference 
# derivative at intermediate points are 4th order centered-difference 
# it uses 4 neighboring points to evaluate derivative at f[i] = (f[i-2] - 8f[i-1] + 8f[i+1] - f[i+2])/12
    m = np.arange(2, N - 2)
    c5[m] = ((f[m - 2] - f[m + 2]) + 8.0 * (f[m + 1] - f[m - 1])) / 12.0

# then evaluate c3,c4 by solving the f(p) = c3*p^3 + c4*p^2 + c5*p + c6 at i and i+1
# we know c5[i],c5[i+1],c6[i],c6[i+1], and f(p)[i] = f[i]
# 2 equations (at i and i+1), 2 unknowns (c3,c4)
    c3 = np.zeros(N)
    c4 = np.zeros(N)
    m = np.arange(N - 1)
    c3[m] = c5[m] + c5[m + 1] - 2.0 * (f[m + 1] - f[m])
    c4[m] = 3.0 * (f[m + 1] - f[m]) - 2.0 * c5[m] - c5[m + 1]
    
# result has shape (number of table-points, 4). 
# each row is (c3,c4,c5,c6) and c6 is just f beacuse c6 = f(p=0)
    return np.stack([c3, c4, c5, f], 1) 


def spline_eval(coef, x, dx):
    """
    evaluate the precomputed LAMMPS cubicspline coefficients at a torch-tensor of positions x given 
    unifrom sampling dx starting at 0 the spline at x (tensor) for samples spaced dx from 0; beyond 
    the last point: its value (LAMMPS)
    coef: result from lammps_spline, shape (number of table points, 4) 
    """
    
    # find the interval f[i]--f[i+1] for which we need to evaluate the cubic polynomial 
    interval_start = torch.clamp((x / dx).floor().long(), 0, coef.shape[0] - 2) 
    
    # find the local-coordinate p inside that interval f[i]--f[i+1] where we need to evaluate f(p)
    p = torch.clamp(x / dx - interval_start.to(x.dtype), max=1.0) 
    
    c = coef[interval_start]
    # Horner's method for evaluating a cubic polynomial $c_3 p^3 + c_4 p^2 + c_5 p + c_6$
    # c[..., 0] is c3, c[..., 1] is c4, c[..., 2] is c5, c[..., 3] is c6
    return ((c[..., 0] * p + c[..., 1]) * p + c[..., 2]) * p + c[..., 3]


class EAM:
    """
    the EAM parameter file contains 3 lookup-tables -- 
        rho(rij): the pairwise electron-density contribution of atom-j to atom-i
        F(rhobar): embedding function, its a function of total electron-density 
        r*phi(r): 
    single-element setfl (eam/alloy) file: F(rhobar), rho(r), phi(r) = (r phi)(r) / r
    """

    def __init__(self, path, device="cpu"):
        # read in the EAM parameter file (from openkim)
        with open(path) as fh: 
            lines = fh.read().splitlines()
        
        # we're supporting only monospecies models
        if int(lines[3].split()[0]) != 1: 
            raise ValueError(f"{path}: only single-element setfl files")

        # get metadata about the param-file
        h = lines[4].split()
        self.nrho = int(h[0])   # the number of tabulated points for F(rhobar)
        self.drhobar = float(h[1]) # the spacing between those rhobar points 
        self.nr   = int(h[2])   # the number of tabulate points for rho(r) and r*phi(r)
        self.dr   = float(h[3]) # the spacing between those r points 
        self.rc   = float(h[4]) # the cutoff radius of model

        # parse the data into a long 1D array [F values, rho values, r*phi values]. the "replace" is just to convert from Fortran scientific notation to Python scientific notation
        v = np.array(" ".join(lines[6:]).replace("D", "E").replace("d", "e").split(), np.float64)
        
        # sanity-check for total lenght of v: len(v) = len(F) + len(rho) + len(r*phi)
        need = self.nrho + self.nr + self.nr
        if len(v) < need:
            raise ValueError(f"{path}: {len(v)} table values, expected {need}")
        
        # sanity-check: rho and r*phi values should be specified atleast upto cutoff-radius
        if (self.nr - 1) * self.dr < self.rc - 1e-9:
            raise ValueError(f"{path}: r tables end before rc")
        
        # split the long 1D array into 3 tables 
        tabs = {"F": v[:self.nrho], "rho": v[self.nrho:self.nrho + self.nr], "rphi": v[self.nrho + self.nr:need]}

        # pre-evaluate the cubic-polynomial coeffs
        # essentially, we've converted the original param-table into a spline-coeffs-table
        # each point F(i*drho), rho(i*dr), r*phi(i*dr) in the original param-file is now replaced with 4 coeffs
        self.coef = {}
        for (k,t) in tabs.items():
            self.coef[k] = torch.tensor(lammps_spline(t),device=device)

# any evaluation of F(rhobar > rhobar_max) must be linearly extrapolated from F(rhobar_max)
        # largest tabulated value for total-electron-density. 
        self.rhobar_max = (self.nrho - 1) * self.drhobar
        
        # cubic-poly coefs for F at the final-intervale, helps to evaluate rhobar_max 
        c3, c4, c5, c6 = self.coef["F"][-2].tolist()            

        # evaluate F(rhobar) and F'(rhobar) at rhobar_max
        self.F_end = c3 + c4 + c5 + c6 # p = 1, hence f(p=1) = c3 + c4 + c5 + c6
        self.dF_end = (3 * c3 + 2 * c4 + c5) / self.drhobar # dF/drhobar at F(rhobar_max)

        
    def F(self, rhobar):
        # embedding function, might require extrapolation beyond rhobar_max 
        
        return torch.where(
            rhobar > self.rhobar_max,
            self.F_end + self.dF_end * (rhobar - self.rhobar_max), # extrapolated value: F(rhobar) = F(rhobar_max) + F'(rhobar_max)*(rhobar - rhobar_max)
            spline_eval(self.coef["F"], rhobar, self.drhobar) # no extrapolation
        )

    def rho(self, r):
        # pairwise contribution of electron-density rho(rij), no extrapolation, straighforward spline-evaluation
        return spline_eval(self.coef["rho"], r, self.dr)

    def phi(self, r):
        # pair-potential r*phi(r)/r = phi(r), no extrapolation, straighforward spline-evaluation
        return spline_eval(self.coef["rphi"], r, self.dr) / r


class CBExact:
    """W(E) = E1(2E + I) - E1(I) (eV/atom): energy of an atom of the perfect FCC lattice (cube axes = x, y, z)
    deformed homogeneously, minus the undeformed one; batched and differentiable in E"""

    def __init__(self, eam, a0=4.0318, margin=1.4, device="cpu"):
        """
        eam: The EAM class object containing F(rhobar), rho(r), phi(r)
        margin: the skin parameter in lammps. need this because some atoms might move into neighborlist during compression

        neighbour vectors up to margin * rc: exact for strains whose smallest principal stretch is > 1 / margin
        """
        self.eam = eam
        self.a0 = a0
        self.rmax = eam.rc * margin

        k = int(math.ceil(self.rmax / a0)) + 1 # the number of FCC cells needed to cover the rcut*margin distance
        g = np.arange(-k, k + 1) # -k,-k+1,...0...k-1,k

        # (nx,ny,nz) vector coordinates for all FCC unit cells around origin
        cells = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3) 
        
        # the four FCC basis atoms inside one conventional cubic cell, in units of a0
        basis = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]]) 
        # (nx+bx, ny+by, nz+bz) are the positions of atom in the cell at (nx,ny,nz)
        
        # all possible a0*(nx+bx, ny+by, nz+bz) combinations
        R = (cells[:, None, :] + basis[None]).reshape(-1, 3) * a0
        
        d = np.linalg.norm(R, axis=1) # distance from the central atom at (0,0,0)
        self.R = torch.tensor(R[(d > 1e-9) & (d < self.rmax)], device=device) # neighborlist in reference-config

        # energy of central atom in an undeformed config 
        self.e_ref = float(self.E1(torch.eye(3, dtype=torch.float64, device=device)[None])[0])

    def _sums(self, C):
        """
        evaluates the pairwise-sum of rho(r) over neighborlist to get rhobar 
        evaluates the pairwise-sum of phi(r) over neighborlist 
        C is the cauchy-green tensor. C = F^T.F
        (rhobar, sum of phi) of the central atom for right Cauchy-Green tensors C: |F R|^2 = R^T C R"""
        
        # neighborlist in deformed-config is r^2 = (F.R)^T.(F.R) = R^T.C.R
        r = torch.sqrt(torch.clamp(torch.einsum("ki,bij,kj->bk", self.R, C, self.R), min=1e-12))
        
        inside = r < self.eam.rc

        rs = torch.where(inside, r, torch.full_like(r, 0.5 * self.eam.rc))           # safe value outside rc
        rhobar = torch.where(inside, self.eam.rho(rs), torch.zeros_like(r)).sum(1)
        sum_phi = torch.where(inside, self.eam.phi(rs), torch.zeros_like(r)).sum(1)
        
        return (rhobar,sum_phi)
                

    def E1(self, C_batch, chunk=20000):
        """
        C_batch is m separate C tensors. 
        This function evaluates the energy for m such tensors in chunks 
        It evaluates this on GPU hence why we can exploit the chunk-wise evaluation
        energy of the central atom (eV) for right Cauchy-Green tensors C (m, 3, 3)
        """
        out = []
        for i in range(0, len(C_batch), chunk):
            rhobar, sum_phi = self._sums(C_batch[i:i + chunk])
            out.append(self.eam.F(rhobar) + 0.5 * sum_phi)
        return torch.cat(out)

    def rhobar(self, E_batch, chunk=20000):
        """
        chunkwise evaluation of rhobar for a large batch of strain-tensors E
        this is actually just a convenience function around _sums. it first converts E_batch into C_batch 
        electron density at the atoms of the lattice strained by E (m, 3, 3); > eam.rhobar_max: F extrapolated
        """
        I = torch.eye(3, dtype=E_batch.dtype, device=E_batch.device)
        
        # C = 2E + I
        return torch.cat([self._sums(2.0 * E_batch[i:i + chunk] + I)[0] for i in range(0, len(E_batch), chunk)])

    def W(self, E):
        # energy of def-config - energy of ref-config
        return self.E1(2.0 * E + torch.eye(3, dtype=E.dtype, device=E.device)) - self.e_ref

    def elastic(self):
        """
        evaluate S0, the first derivative of W w.r.t strain at zero strain 
        evaluate C0, the second derivative of W w.r.t strain at zero deformation 
        warning: this C0 is not the cauchy-green tensor F^T.F, C0 is the fourth-order elastic stiffness tensor
        the derivatives are evaluated using pytorch autodiff. Hence why we need the helper function f 
        this function's output is basically a constant for a given EAM object and its evaluated only once
        reference stress S0 = dW/dE (3, 3) and elastic constants C = d2W/dE2 (3, 3, 3, 3) at E = 0, eV/atom
        """
        def W_wrapper(e9):
            # just a thin wrapper around W because W expects a batch. 
            E = e9.view(1, 3, 3) # wrap it as a batch size of 1
            return self.W(0.5 * (E + E.transpose(1, 2)))[0]

        z = torch.zeros(9, dtype=torch.float64, device=self.R.device)

        # first and secondd derivative of W w.r.t strain at zero strain
        S0 = torch.autograd.functional.jacobian(W_wrapper, z).view(3, 3) # 2nd order tensor 
        C0 = torch.autograd.functional.hessian(W_wrapper, z).view(3, 3, 3, 3) # 4th order tensor

        return S0, C0

    def covered(self, E_batch):
        """
        True where the neighbour list reaches every neighbour within rc (smallest stretch * rmax > rc);
        eigenvalues on the CPU (the batched CUDA solver can ask for huge workspaces)
        """
        C_batch = (2.0 * E_batch.detach() + torch.eye(3, dtype=E_batch.dtype, device=E_batch.device)).double().cpu()
        
        # evaluate principal stretches (eigvals) 
        # eigvalsh returns eigvals in ascending order. so [0] selects the smallest eigenval
        batchsize = 10**6
        lam = torch.cat([torch.linalg.eigvalsh(C_batch[i:i + batchsize])[:, 0] for i in range(0, len(C_batch), batchsize)])
        
        # check that lambda_min * margin * rcut > rcut 
        return (torch.sqrt(torch.clamp(lam, min=0)) * self.rmax > self.eam.rc).to(E_batch.device)


def energy_stress(Wfun, E_batch, chunk=50000):
    """
    evaluates first derivative of W w.r.t strain 
    similar to the elastic function above except it evaluates it for non-zero strain
    W (m,) and symmetrized dW/dE (m, 3, 3), float64, in chunks
    """
    Ws, Ss = [], []
    for i in range(0, len(E_batch), chunk):
        e_chunk = E_batch[i:i + chunk].clone().requires_grad_(True)
        W_chunk = Wfun(e_chunk).double()
        g_chunk = torch.autograd.grad(W_chunk.sum(), e_chunk)[0]
        Ws.append(W_chunk.detach())
        Ss.append((0.5 * (g_chunk + g_chunk.transpose(1, 2))).detach())
    return torch.cat(Ws), torch.cat(Ss)


def element_strain(x, T, Dinv):
    """
    batch-wise operation for computing E for a batch of tets
    evaluate deformation-gradient for all tets. 
    Dinv is d/dX derivative w.r.t ref-config
    x: position of all nodes 
    T: shape(m,4) indices of which 4 nodes belong to a tet
    Green-Lagrange strains (m, 3, 3) of tetrahedra T (m, 4) at positions x: F = [x1-x0, x2-x0, x3-x0] Dm^-1
    """
    xe = x[T.long()]                                   # int32 indices fail on older PyTorch (1.13)
    F = (xe[:, 1:] - xe[:, :1]).transpose(1, 2) @ Dinv
    return 0.5 * (F.transpose(1, 2) @ F - torch.eye(3, dtype=x.dtype, device=x.device))


def eam_energies(eam, x, pairs, e_ref=0.0):
    """
    compute the per-atom EAM energy of a bunch of atoms at positions x 

    per-atom EAM energies F(rhobar_i) + 1/2 sum_j phi(r_ij) - e_ref of atoms x (n, 3) over unordered pairs
    (P, 2) (each pair once; pairs with r >= rc contribute nothing); returns (energies (n,), rhobar (n,))
    """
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
