import torch
import torch.nn as nn
from einops import einsum

class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, eps: float = 1e-5, device=None, dtype=None):
        """
        w1_weight: Float[Tensor, " d_ff d_model"],
        w2_weight: Float[Tensor, " d_model d_ff"],
        w3_weight: Float[Tensor, " d_ff d_model"],
        You should set dff to approximately 8/3 × dmodel in your implementation, while ensuring that
        the dimensionality of the inner feed-forward layer is a multiple of 64 to make good use of your hardware. 
        """
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.W1 = nn.Parameter(torch.empty(d_ff, d_model, device=device, dtype=dtype))
        self.W2 = nn.Parameter(torch.empty(d_model, d_ff, device=device, dtype=dtype))
        self.W3 = nn.Parameter(torch.empty(d_ff, d_model, device=device, dtype=dtype))


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        '''
        x: ... d_model
        output: W2(SiLU(W1x) ⊙ W3x), 
        ⊙ is element-wise multiplication, in np/torch, just use *

        Where: 
        SiLU(x) = x · σ(x) = x / (1 + e^-x)
        SiLU(Wx) = Wx · σ(Wx) = Wx / (1 + e^-Wx)
        '''
        # silu = self.W1 * x * torch.sigmoid(self.W1 * x)
        # result = self.W2 * (silu ⊙ (self.W3 * x))
        wx_1 = einsum(self.W1, x, "d_ff d_model, ... d_model -> ... d_ff ")
        silu = wx_1 * torch.sigmoid(wx_1)
        wx_3 = einsum(self.W3, x, "d_ff d_model, ... d_model -> ... d_ff ")
        result = einsum(self.W2, silu * wx_3, "d_model d_ff, ... d_ff -> ... d_model")
        return result



# cd /mnt/c/Users/User/Desktop/cs336/assignment1-basics-main
# uv run python cs336_basics/embed.py
# uv run pytest tests/ -k test_swiglu