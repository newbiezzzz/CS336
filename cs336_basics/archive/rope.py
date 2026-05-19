import torch
import torch.nn as nn
# from einops import einsum

class RoPE(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        """
        theta: float Θ value for the RoPE
        d_k: int dimension of query and key vectors
        max_seq_len: int Maximum sequence length that will be inputted
        device: torch.device | None = None Device to store the buffer on
        """
        super().__init__()

        k = torch.arange(d_k // 2).unsqueeze(0)  # (1, d_k//2)
        i = torch.arange(max_seq_len).unsqueeze(1)  # (max_seq_len, 1)

        # Formula is angle = i / theta^[(2k-2)/d]
        # Where, k = {1, ... , d_k // 2}, i = {1, ... , max_seq_len} 
        angle = i / (theta ** (2 * k / d_k)) # shape (max_seq_len, d_k//2)    
    
        
        # Lastly, R(angle) = [cos(a) -sin(a), sin(a) cos(a)]
        # R(angle) shape is (max_seq_len, d_k//2) 
        cos_table = torch.cos(angle)
        sin_table = torch.sin(angle)
        self.register_buffer("cos_table", cos_table, persistent=False)
        self.register_buffer("sin_table", sin_table, persistent=False)
        

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        '''
        Process an input tensor of shape (..., seq_len, d_k) and return a tensor of the same shape.
        Note that you should tolerate x with an arbitrary number of batch dimensions. You should
        assume that the token positions are a tensor of shape (..., seq_len) specifying the token
        positions of x along the sequence dimension.
        '''

        # Get x and y
        even = x[..., 0::2] # (..., seq_len, d_k // 2)
        odd = x[..., 1::2] # (..., seq_len, d_k // 2)

        # Select cos/sin rows based on token positions
        # cos_table is (max_seq_len, d_k//2)
        # token_positions is (..., seq_len)
        cos_t = self.cos_table[token_positions]   # (..., seq_len, d_k//2)
        sin_t = self.sin_table[token_positions]   # (..., seq_len, d_k//2)

        # Apply rotation
        r_even = even * cos_t - odd * sin_t
        r_odd  = even * sin_t + odd * cos_t

        # Fill it in
        r = torch.empty_like(x)
        r[..., 0::2] = r_even
        r[..., 1::2] = r_odd
        return r



# cd /mnt/c/Users/User/Desktop/cs336/assignment1-basics-main
# uv run python cs336_basics/rope.py
# uv run pytest tests/ -k test_rope