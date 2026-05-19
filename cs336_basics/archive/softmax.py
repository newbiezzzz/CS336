import torch
import torch.nn as nn


class Softmax(nn.Module):
    def __init__(self, device=None):
        """
        """
        super().__init__()

        

    def forward(self, in_features, dim: int) -> torch.Tensor:
        '''
        in_features: Float[Tensor, " ..."]
        out: Float[Tensor, "..."]:
        '''
        # subtract max for numerical stability
        # .values to get the values instead of tuples
        exp = torch.exp(in_features - in_features.max(dim=dim, keepdim=True).values)
        sum_exp = exp.sum(dim=dim, keepdim=True)
        return exp / sum_exp




# cd /mnt/c/Users/User/Desktop/cs336/assignment1-basics-main
# uv run python cs336_basics/softmax.py
# uv run pytest tests/ -k st_softmax_matches_pytorch