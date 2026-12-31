"""
The CB MLP - its trained on tet-element dataset. input is strain-tensor E from nodal positions. target is W,S. 
it uses element_strain routine from cbexact.py for splitting the predicted W into nodal energies.
the errors are evaluated on per-node

the harmonic+sym model incorporates the 10 symmetric combinations of a strain tensor. they span powers from 1 to 6 but higher degree 
terms tend to blow up for the same strain and thats not good for an MLP so we need to perform a degree-based, symmetry-preserving 
normalization. hence we divide by (1 + e^2)^(k-1)/2 to keep all 10 components of the feaeture-vector roughly the same magintude. 

this code was written with the anticipation of doing ablations to compare 3 models - mlp, harmonic, harmonic+sym 
    mlp - simple, just the 6 independant terms of |E| tensor 
    harmonic - feature vector is simple, 6 independant terms of |E| tensor but now we make the mlp predict the third-order and higher terms. the coefficients for the linear (S0) and quadratic term (C0) are evaluated using CBExact at zero strain. so the mlp predicts the nonlinear correction to zero-strain
    harmonic+sym - the feature vector is 10 symmetry-preserving combinations of |E| tensor with a degree-based, symmetry-preserving normalization technique 

Cauchy-Born MLP: the energy per atom W(E) of an element from its Green-Lagrange strain E, and
QC3D's local node energies E_alpha = sum_e tet_w[e, alpha] W(E_e) (mod_element.F90, Average_Local).

Forms (an ablation ladder; harmonic+sym is the model, the others are its baselines), e = E / strain_scale:
    mlp           W = mu + scale g(6 Voigt components of e)
    harmonic      W = S0:E + 1/2 E:C:E + scale |e|^2 (g(Voigt e) - g(0))
    harmonic+sym  as harmonic, g of the 10 cubic invariants of e: W exactly invariant under the cube's 48 operations
S0, C: stress and elastic constants of the reference crystal (exact, from cbexact.CBExact.elastic; set_elastic).
The harmonic forms have W(0) = 0, dW/dE(0) = S0, d2W/dE2(0) = C exactly: g only adds terms of order |E|^3.
"""
import itertools
import math

import torch
from torch import nn

from ..layers import MLP

FORMS = ("mlp", "harmonic", "harmonic+sym")


def cube_ops(dtype=torch.float64, device="cpu"):
    """All 48 rotation and reflection matrices (3, 3) that map a cube onto itself.
    Each matrix has one +1 or -1 per row and column (6 axis permutations x 8 sign flips).

    Example (swap x and y, flip z):
        [[ 0.,  1.,  0.],
         [ 1.,  0.,  0.],
         [ 0.,  0., -1.]]
    """
    ops = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            P = torch.zeros(3, 3, dtype=dtype, device=device)
            for i, j in enumerate(perm):
                P[i, j] = signs[i]
            ops.append(P)
    return torch.stack(ops)


def cubic_invariants(e):
    """10 numbers summarizing symmetric strain e (m, 3, 3) that stay the same under all 48 cube
    rotations and reflections (so e and P e P^T give identical output). Higher-degree terms are
    scaled down by (1 + |e|^2)^((k - 1) / 2) so they grow linearly at large strains instead of blowing up.

    Example: for e = diag(1, 0, 0) (so |e|^2 = 1, off-diagonal d = 0):
        [1.0, 0.0, 0.707, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0]
        # non-zero entries: trace (1 / 2^0), sum a^2 (1 / 2^0.5), sum a^3 (1 / 2^1)
    """
    a = torch.diagonal(e, dim1=1, dim2=2)
    d = torch.stack([e[:, 1, 2], e[:, 0, 2], e[:, 0, 1]], 1)
    q = d * d
    feats = [(a.sum(1), 1), (q.sum(1), 2), ((a * a).sum(1), 2), ((a * q).sum(1), 3), ((q * q).sum(1), 4),
             ((a ** 3).sum(1), 3), ((a * a * q).sum(1), 4), ((a * q * q).sum(1), 5), ((q ** 3).sum(1), 6),
             (d.prod(1), 3)]
    n2 = (a * a).sum(1) + 2.0 * q.sum(1)
    return torch.stack([f / (1.0 + n2) ** ((k - 1) / 2.0) for f, k in feats], 1)

def voigt(e):
    r2 = math.sqrt(2.0)
    return torch.stack([e[:, 0, 0], e[:, 1, 1], e[:, 2, 2], r2 * e[:, 0, 1], r2 * e[:, 1, 2], r2 * e[:, 0, 2]], 1)


class CBLocalMLP(nn.Module):
    def __init__(self, hidden=128, form="harmonic+sym", mu=0.0, scale=1.0, strain_scale=0.02, depth=2):
        super().__init__()
        if form not in FORMS:
            raise ValueError(f"form {form!r}: one of {FORMS}")
        fv_dim = 10 if form == "harmonic+sym" else 6 # feature-vector dimension

        self.net = MLP(n_in = fv_dim, n_out=1, hidden=hidden, layernorm=False, depth=depth)
        self.register_buffer("form_id", torch.tensor(FORMS.index(form)))       # saved with the weights
        self.register_buffer("mu", torch.tensor(float(mu)))
        self.register_buffer("scale", torch.tensor(float(scale)))
        self.register_buffer("S0", torch.zeros(3, 3, dtype=torch.float64))
        self.register_buffer("C", torch.zeros(3, 3, 3, 3, dtype=torch.float64))
        self.strain_scale = strain_scale
        self.form = form                                                       # not read from form_id: Python would wait for the GPU
        self.elastic_set = False                                               # energy() looks at C until it was found set once

    def _load_from_state_dict(self, sd, prefix, *args, **kwargs):
        k = prefix + "form_id"
        if k in sd and int(sd[k]) != int(self.form_id):
            raise RuntimeError(f"checkpoint has form {FORMS[int(sd[k])]!r}, model built as {self.form!r}")
        super()._load_from_state_dict(sd, prefix, *args, **kwargs)

    def set_elastic(self, S0, C):
        """
        this function doesnt do anything physically significant. 
        it takes the S0 (stress-tensor at zero-strain) and averages them over the 48 symmetric permutations of S0
        theoretically speaking, those 48 permuations should be identical to the original S0 so the averaging process shouldnt change S0's value 
        Same averaging process is also done for C (the zero-strain stiffness-tensor)
        S0 and C are stress/stiffness at zero-strain. they are set externally by train.py 
        S0 (3, 3), C (3, 3, 3, 3), averaged over the cube operations (exact for a cubic crystal; removes round-off)"""
        
        # P is a tensor of shapre 48 x 3 x 3
        P = cube_ops(torch.float64, self.S0.device) 
        
        # compute P.S0.P^T for each of the 48 P and average over 48
        # $S'_{ij} = \sum_{a,b} P_{ia} P_{jb} S_{ab}$
        
        self.S0.copy_(torch.einsum("pia,pjb,ab->ij", P, P, S0.double()) / len(P)) 
        
        # compute average of C over P
        # $C'_{ijkl} = \sum_{a,b,c,d} P_{ia} P_{jb} P_{kc} P_{ld} \, C_{abcd}$
        self.C.copy_(torch.einsum("pia,pjb,pkc,pld,abcd->ijkl", P, P, P, P, C.double()) / len(P))

    def energy(self, E):
        """
        CB-MLP predicts energy for strain E
        W (m,) eV/atom for symmetric strains E (m, 3, 3)
        """
        dtype = self.net.net[0].weight.dtype
        e = E.double() / self.strain_scale
        if self.form == "mlp":
            return self.mu + self.scale * self.net(voigt(e).to(dtype))[:, 0]
        if not self.elastic_set:
            self.elastic_set = bool(self.C.abs().sum() > 0)
            if not self.elastic_set:
                raise RuntimeError(f"form {self.form!r}: elastic constants not set (set_elastic)")
        Ed = E.double()
        S0, C = self.S0.double(), self.C.double()                       # float64 even after .float()
        
        # evaluate the zero-strain harmonic contribution to the energy = S0*E + 0.5*C*E^2
        harm = torch.einsum("ij,bij->b", S0, Ed) + 0.5 * torch.einsum("bij,ijkl,bkl->b", Ed, C, Ed) 
        
        # create feature-vector (10D cubic_invariants or 6D voigt) 
        feat_E = None # feature-vector for current strain E
        feat_Z = None # feature-vector for zero-strain state 
        zero_strain = torch.zeros(1, 3, 3, dtype=e.dtype, device=e.device) # zero-strain tensor
        if self.form == "harmonic": # for harmonic-MLP construct the 6-D feature-vector
            feat_E = voigt(e).to(dtype)
            feat_Z = voigt(zero_strain).to(dtype)
        else: # for harmonic+sym construct the 10-D feature-vector
            feat_E = cubic_invariants(e).to(dtype)
            feat_Z = cubic_invariants(zero_strain).to(dtype)

        g = self.net(feat_E)[:, 0] - self.net(feat_Z)[0, 0] # subtract zero-strain evaluation from every evaluation
        
        # g is the zero-subtracted MLP-output 
        # final energy has 2 terms 
        #       the first term is the zero-strain harmonic term we evaluated earlier
        #       the second term is the anharmonic non-linear contrbution. 
        return harm.to(dtype) + self.scale * (e * e).sum((1, 2)).to(dtype) * g

    def node_energies(self, x, tets, Dinv, tet_w):
        """
        split the tet-elements energy W into individual node's contribution 
        x : deformed configuration 
        tets : connectivity matrix of shape (num_tets,4) - which node is connected to which node?
        tet_w : weight matrix of shape (num_tets,4) - how is the tet's W split across each of its 4 nodes? 
        Dinv : d/dX, the derivative w.r.t reference configuatoin. Helps speed-up computing deformation-gradient

        QC3D's local energies (n,) of nodes x (n, 3): sum over elements of tet_w[e, alpha] W(E_e)
        """
        
        from ..cbexact import element_strain # import it in here to avoid circular import issues 
        
        # evaluate strains of all tets in one go. then evaluate energies of all tets in one go. parallelized on a GPU 
        W_elem = self.energy(element_strain(x, tets.long(), Dinv.to(x.dtype)))
        
        # conrtib is a 1D array of length (num_tets * 4) and it contains each tet's contribution to its 4 nodes 
        contrib = (tet_w.to(W_elem.dtype) * W_elem[:, None]).reshape(-1) 

        # in contrib, the same node appears multiple times because tets share nodes. 
        # so to get the energy of a node, contrib needs to be summed over each unique node. 
        E_node = torch.zeros(len(x), dtype=W_elem.dtype, device=x.device) # a placeholder of zeros
        node_idx = tets.reshape(-1).long()
        # index_add is a scatter-reduce operation. it accumulate all element contributions onto their respective nodes
        return E_node.index_add(0, node_idx, contrib)
