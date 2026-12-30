"""
The optimizers for stage 1, chosen by the settings optimizer, beta1, beta2, weight_decay, precond_every.

    adamw   PyTorch's AdamW
    soap    Adam in a rotated coordinate system (Vyas et al. 2024, arXiv 2409.11321)

Why soap: the loss surface is a long narrow valley. Adam scales every weight separately, so it only copes well with
valleys that run along the weight axes. SOAP first finds the valley's own axes and does its Adam step along those.
For a weight matrix (n_out x n_in) with gradient g the axes come from two running averages:
    A = average of g g^T   (n_out x n_out)      its eigenvectors QA: axes among the outputs
    B = average of g^T g   (n_in x n_in)        its eigenvectors QB: axes among the inputs
    rotated gradient = QA^T g QB
Biases are vectors: they get a plain Adam step. The axes turn slowly, so they are updated every precond_every steps.
"""
import math

import torch


class SOAP(torch.optim.Optimizer):
    def __init__(self, params, lr=3e-3, betas=(0.95, 0.95), weight_decay=0.001, precond_every=10, eps=1e-8):
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay, precond_every=precond_every, eps=eps))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, (beta1, beta2), eps = group["lr"], group["betas"], group["eps"]
            for w in group["params"]:
                g, st = w.grad, self.state[w]
                is_matrix = w.ndim == 2

                if not st:                                       # first call: no step yet, only set up the averages and axes
                    st["t"] = 0
                    st["m"], st["v"] = torch.zeros_like(w), torch.zeros_like(w)
                    if is_matrix:
                        st["A"], st["B"] = g @ g.T, g.T @ g
                        st["QA"], st["QB"] = first_axes(st["A"]), first_axes(st["B"])
                    continue

                st["t"] += 1
                correct1, correct2 = 1 - beta1 ** st["t"], 1 - beta2 ** st["t"]      # Adam's correction for the zero start
                st["m"].lerp_(g, 1 - beta1)                                          # average gradient, not rotated
                m = st["m"]
                if is_matrix:
                    QA, QB = st["QA"], st["QB"]
                    g_rot, m = QA.T @ g @ QB, QA.T @ m @ QB
                else:
                    g_rot = g
                st["v"].lerp_(g_rot * g_rot, 1 - beta2)                              # average squared gradient, rotated
                update = (m / correct1) / ((st["v"] / correct2).sqrt() + eps)
                if is_matrix:
                    update = QA @ update @ QB.T                                      # back to the weights' own axes
                w.mul_(1 - lr * group["weight_decay"])                               # as AdamW
                w.sub_(update, alpha=lr)

                if is_matrix:
                    st["A"].lerp_(g @ g.T, 1 - beta2)
                    st["B"].lerp_(g.T @ g, 1 - beta2)
                    if st["t"] % group["precond_every"] == 0:
                        st["QA"], order = turn_axes(st["A"], QA)
                        st["v"] = st["v"][order]                                     # v follows its axes
                        st["QB"], order = turn_axes(st["B"], QB)
                        st["v"] = st["v"][:, order]


def first_axes(A):
    """eigenvectors of the symmetric matrix A, largest eigenvalue first"""
    return torch.linalg.eigh(A.double())[1].flip(1).to(A.dtype)


def turn_axes(A, Q):
    """old axes Q -> axes of the updated A by one step of orthogonal iteration (much cheaper than new eigenvectors);
    also the order the old axes were sorted into, largest first"""
    order = ((A @ Q) * Q).sum(0).argsort(descending=True)
    return torch.linalg.qr(A @ Q[:, order])[0], order


def make_optimizer(params, cfg):
    """the optimizer of the settings cfg (train.CONFIG)"""
    common = dict(lr=cfg["lr"], betas=(cfg["beta1"], cfg["beta2"]), weight_decay=cfg["weight_decay"])
    if cfg["optimizer"] == "adamw":
        return torch.optim.AdamW(params, **common)
    if cfg["optimizer"] == "soap":
        return SOAP(params, precond_every=cfg["precond_every"], **common)
    raise ValueError(f"optimizer {cfg['optimizer']!r}: adamw or soap")
