import torch
import torch.nn as nn
from einops import einsum
from .softmax import Softmax
import math

class Scaled_attention(nn.Module):
    def __init__(self, device=None):
        """
        """
        super().__init__()

        

    def forward(self, Q, K, V, mask):
        '''
        Formula: attention(q,k,v) = softmax(QK/sqrt(d_k)) * V
        Q: Float[Tensor, " ... queries d_k"],
        K: Float[Tensor, " ... keys d_k"],
        V: Float[Tensor, " ... values d_v"],
        mask: Bool[Tensor, " ... queries keys"] | None = None,

        Return: Float[Tensor, " ... queries d_v"]:
        '''
        d_k = Q.shape[-1]
        scores = einsum(Q, K, "... queries d_k, ... key d_k -> ... queries key")
        # ~mask inverts the boolean: True → False, False → True
        # masked_fill sets the positions where the condition is True to the given value (-inf)
        if mask is not None:
            scores = scores.masked_fill(~mask, float('-inf'))

        # return softmax(in_features, dim)
        softmax = Softmax()
        out = einsum(softmax(scores / math.sqrt(d_k), dim=-1), V, "... queries key, ... key d_v -> ... queries d_v")

        return out


# cd /mnt/c/Users/User/Desktop/cs336/assignment1-basics-main
# uv run python cs336_basics/scaled_attention.py
# uv run pytest tests/ -k test_scaled_dot_product_attention