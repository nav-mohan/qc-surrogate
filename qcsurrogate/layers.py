"""
This is just a feed-forward MLP. 
default of 2 hidden layers (deserves ablation)
uses sigmoidal-linear-unit activation function x/( 1 + exp{-x} ) i.e ReLU but smooth at zeros
its the basic building block used by the cauchy-born mlp and the nonlocal-gnn
"""

from torch import nn


class MLP(nn.Module):
    """depth hidden layers of width hidden with SiLU (default 2: Linear-SiLU-Linear-SiLU-Linear), optional LayerNorm
    on the output"""

    def __init__(self, n_in, n_out, hidden=32, layernorm=True, depth=2):
        super().__init__()
        if depth < 1:
            raise ValueError("depth >= 1")

        layers = [nn.Linear(n_in, hidden), nn.SiLU()]
        for _ in range(depth - 1):
            layers += [nn.Linear(hidden, hidden), nn.SiLU()]

        self.net = nn.Sequential(*layers, nn.Linear(hidden, n_out))
        self.norm = nn.LayerNorm(n_out) if layernorm else nn.Identity()

    def forward(self, x):
        return self.norm(self.net(x))
