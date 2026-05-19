import torch
import torch.nn as nn
# from einops import einsum

class Embedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim,  device=None, dtype=None):
        """
        num_embeddings: int Size of the vocabulary
        embedding_dim: int Dimension of the embedding vectors, i.e., dmodel
        device: torch.device | None = None Device to store the parameters on
        dtype: torch.dtype | None = None Data type of the parameters
        """
        super().__init__()
        # self.W = nn.Parameter(torch.empty(out_features, in_features, device=device, dtype=dtype))
        # Each token_id has their own embeddings,
        # Token ID 1: [0.1, 0.2] | Token ID 2: [0.3, 0.4] 
        # 2 tokens ID with each has 4 embeddings -> self.W = 2 x 4
        self.W = nn.Parameter(torch.empty(num_embeddings, embedding_dim, device=device, dtype=dtype))

        # Weight initialization, mean = 0, std = 1, truncated at [−3, 3].
        nn.init.trunc_normal_(self.W, mean=0.0, std=1, a=-3, b=3)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        '''Lookup the embedding vectors for the given token IDs. '''
        # Input: token_ids: (batch_size, num_embeddings)
        # Output: (batch_size, num_embeddings, d_model)

        # Example: token_ids: [[0, 1], [1, 0]], shape [2, 2]
        # self.W[[[0, 1], [1, 0]]] = [ [[0.1, 0.2], [0.3, 0.4]], [[0.3, 0.4], [0.1, 0.2]] ] -> shape [2, 2, 2]
        return self.W[token_ids]


# cd /mnt/c/Users/User/Desktop/cs336/assignment1-basics-main
# uv run python cs336_basics/embed.py
# uv run pytest tests/ -k test_embedding