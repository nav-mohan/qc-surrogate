"""
implements residual-based-adaptive-districution (RAD, Wu et. al 2022)
keeps a pool of training strains on the gpu and redraws batches biased toward whichever strains has hihgest errors 

Training strains for stage 1, drawn in proportion to the model's current error (RAD, Wu et al. 2022, arXiv 2207.10289).

    s = Sampler(CBExact(eam, margin=1.6, device=dev), bank="DATA/strain_bank_train.npz", gen_share=0.5, seed=0)
    s.refresh()                      # warm-up: a new pool, drawn from evenly
    s.refresh(score)                 # after it: a new pool, drawn from by error; every ~1000 steps
    i = s.draw(8192)                 # every step: positions in s.E, s.W, s.S

The pool: strains with their exact W and S (cbexact, calculated once per pool), in two parts:
    bank        real QC3D strains, picked evenly from the bank as stored (already richer in rare strains than QC3D)
    generated   uniform direction in the 6-D space of symmetric tensors, |E| uniform in [0, emax], det F within detF
gen_share is the generated part's share of the pool and of every mini-batch; 1: no bank needed, 0: bank only.
score(E, W, S) returns every strain's error (m,), e.g. its training loss. Within each part, strain i is drawn (with
replacement) with probability proportional to score_i / mean(score) + c. The parts never compete for draws.
"""
import numpy as np
import torch

from ..cbexact import energy_stress


def random_directions(n, gen):
    """
    draws a 6D standard normal vector, normalizes it to unit length, divides the shear components by 1.414 to make the resulting |E| = 1
    (n, 3, 3) symmetric tensors of Frobenius norm 1, uniform over directions in 6-D
    """
    v = torch.randn(n, 6, dtype=torch.float64, device=gen.device, generator=gen)
    v = v / torch.linalg.norm(v, dim=1, keepdim=True)
    v[:, 3:] /= 2 ** 0.5                                                                 # each shear counts twice in the norm
    return v[:, [0, 5, 4, 5, 1, 3, 4, 3, 2]].view(-1, 3, 3)


def generate(n, emax, detF, gen):
    """
    - multplies those unit-directions by a random mangitude uniform in [0,emax]
    - computes the volume ratio J = det(F) 
    - rejetcs/redraws anystrains outside the 0.6 < det(F) < 1.5
    n strains (n, 3, 3): random direction, |E| uniform in [0, emax]; those with det F outside detF are redrawn"""
    out, have = [], 0
    while have < n:
        E = random_directions(n, gen) * (emax * torch.rand(n, 1, 1, dtype=torch.float64, device=gen.device, generator=gen))
        C = 2 * E + torch.eye(3, dtype=E.dtype, device=E.device)
        J = torch.linalg.det(C).clamp(min=0).sqrt()
        out.append(E[(J > detF[0]) & (J < detF[1])])
        have += len(out[-1])
    return torch.cat(out)[:n]

# the sampler pool 
class Sampler:
    def __init__(self, cbx, bank=None, gen_share=0.5, pool=1000000, emax=0.30, detF=(0.6, 1.5), c=1.0, seed=0):
        """
        - splits a pool of size 1M into 2 independant slices 
            - bank: 0.5M real qc3d strains loaded from strain_bank_train.npz. kept on cpu in float32 to save gpu memory 
            - generated: 0.5M fresh random strains covering all 6D directions out to emax
        - by default gen_share = 0.5 i.e 50-50 split between bank and generated
        cbx: CBExact on the training device; its margin must cover the generated strains (1.6 for emax 0.30)
        """
        if not 0 <= gen_share <= 1 or (gen_share < 1 and bank is None):
            raise ValueError(f"gen_share {gen_share}: needs a value in [0, 1], and a bank unless it is 1")
        self.cbx, self.gen_share, self.emax, self.detF, self.c = cbx, gen_share, emax, detF, c
        self.gen = torch.Generator(device=cbx.R.device).manual_seed(seed)
        self.bank = None
        if gen_share < 1:
            with np.load(bank) as z:
                self.bank = torch.from_numpy(z["E"])                                     # stays on the CPU (float32)
        n_gen = round(pool * gen_share)
        self.parts = [p for p in (("bank", 0, pool - n_gen), ("generated", pool - n_gen, pool)) if p[2] > p[1]]
        self.score = None

    def refresh(self, score_lambda=None):
        """
        - rebuilds the 1M pool periodically (every ~1000 steps)
        - keep log of the loss 
            - max_repeats is the max number of times a single strain was drawn 
            - top_fixed is the pool's worst 1% strains, ratio of before and after training on the pool. ratio < 1 means training improved those errors 
        - pick random strains from bank. this is uniformly sampled because the bank is already thinned. 
        - generate new ones 
        - computes exact W,S using cbexact and evaluates the score of the model s_i for each strain i
        - then redraw strain i with probability p_i = s_i/mean(s_i) + c where c is just some constant. it ensures that we dont completely ignore strains that the model has learned well. 
        - score_lambda is a callable function. not a value. we can externally define how the Sampler should score errors

        a new pool, weighted by score_lambda(E, W, S) (None: drawn from evenly). Returns numbers to log about the old pool
        (max_repeats: most draws of one strain; top_fixed: its 1 % worst strains' mean score now / when it was made)
        and, per part of the new one, the mean score and the share of draws going to its 1 % worst strains"""
        
        sampler_info = {}
        dev = self.gen.device

        if self.score is not None:
            sampler_info["max_repeats"] = int(self.drawn.max())
            if score_lambda is not None:
                top = self.score.topk(max(1, len(self.score) // 100)).indices
                sampler_info["top_fixed"] = float(score_lambda(self.E[top], self.W[top], self.S[top]).double().mean() / self.score[top].mean())
        
        E = []
        
        for name, a, b in self.parts:
            if name == "bank":
                i = torch.randint(len(self.bank), (b - a,), device=dev, generator=self.gen).cpu()
                E.append(self.bank[i].to(dev).double()[:, [0, 5, 4, 5, 1, 3, 4, 3, 2]].view(-1, 3, 3)) # that strange index is just rearraning [e0,e1,e2,e3,e4,e5] --> [[e0 e5 e4] [e5 e1 e3] [e4 e3 e2]]
            else:
                E.append(generate(b - a, self.emax, self.detF, self.gen))
        self.E = torch.cat(E)
        if not bool(self.cbx.covered(self.E).all()):
            raise ValueError("a strain reaches beyond cbexact's neighbour list: raise its margin")
        self.W, self.S = energy_stress(self.cbx.W, self.E)
        self.drawn = torch.zeros(len(self.E), dtype=torch.long, device=dev)
        self.score = None 
        if score_lambda is not None:
            self.score = score_lambda(self.E, self.W, self.S).double()
            if not bool((torch.isfinite(self.score) & (self.score >= 0)).all()):
                raise ValueError("score: negative or not finite")
        self.cdf = []
        for name, a, b in self.parts:
            p = torch.ones(b - a, dtype=torch.float64, device=dev)
            if score_lambda is not None:
                s = self.score[a:b]
                p = s / s.mean().clamp(min=1e-300) + self.c
                sampler_info[f"{name}_score"] = float(s.mean())
                sampler_info[f"{name}_top_share"] = float(p[s.topk(max(1, len(s) // 100)).indices].sum() / p.sum())
            cdf = p.cumsum(0)
            self.cdf.append(cdf / cdf[-1])
        return sampler_info

    def draw(self, n):
        """
        - every training step draws n strains using p_i = s_i/mean(s_i) + c
        their positions (n,) in the pool; gen_share of them generated"""
        i = []
        for (name, a, b), cdf in zip(self.parts, self.cdf):
            m = n if len(self.parts) == 1 else round(n * self.gen_share) if name == "generated" else n - round(n * self.gen_share)
            u = torch.rand(m, dtype=torch.float64, device=self.gen.device, generator=self.gen)
            i.append(a + torch.searchsorted(cdf, u, right=True).clamp(max=b - a - 1))
        i = torch.cat(i)
        self.drawn.index_add_(0, i, torch.ones_like(i))                                  # not bincount: Python would wait for the GPU
        return i

    def batch(self, n):
        """(E (n, 3, 3), W (n,), S (n, 3, 3)) of n drawn strains, float64"""
        i = self.draw(n)
        return self.E[i], self.W[i], self.S[i]
