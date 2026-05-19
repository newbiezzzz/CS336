import torch
import torch.nn as nn
from einops import einsum
import math

class Linear(nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):
        """
        in_features: int final dimension of the input
        out_features: int final dimension of the output
        device: torch.device | None = None
        dtype: torch.dtype | None = None
        """
        super().__init__()
        self.W = nn.Parameter(torch.empty(out_features, in_features, device=device, dtype=dtype))

        # Weight initialization, mean = 0, std = 2/(in+out), truncated at [−3σ, 3σ].
        var = 2.0 / (in_features + out_features)
        std = math.sqrt(var)
        nn.init.trunc_normal_(self.W, mean=0.0, std=std, a=-3*std, b=3*std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return einsum(x, self.W, "... d_in, d_out d_in -> ... d_out")
        # return einsum(self.W, x, "d_out d_in, ... d_in -> ... d_out")
    ## Example: Einsum is self-documenting and robust
    # # D A -> Y
    # Y = einsum(D, A, "batch sequence d_in, d_out d_in -> batch sequence d_out")

# cd /mnt/c/Users/User/Desktop/cs336/assignment1-basics-main
# uv run python cs336_basics/linear.py
# uv run pytest tests/ -k test_linear