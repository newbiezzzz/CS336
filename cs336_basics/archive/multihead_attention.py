import torch
import torch.nn as nn
from einops import einsum
from einops import rearrange
from .scaled_attention import Scaled_attention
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
        self.W = nn.Parameter(torch.empty((out_features, in_features), device=device, dtype=dtype))

        # Weight initialization, mean = 0, std = 2/(in+out), truncated at [−3σ, 3σ].
        var = 2.0 / (in_features + out_features)
        std = math.sqrt(var)
        nn.init.trunc_normal_(self.W, mean=0.0, std=std, a=-3*std, b=3*std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return einsum(x, self.W, "... d_in, d_out d_in -> ... d_out")


class Multihead_attention(nn.Module):
    def __init__(self, d_model, num_heads, device=None, dtype=None):
        """
        d_model (int): Dimensionality of the feedforward input and output.
        num_heads (int): Number of heads to use in multi-headed attention.
        max_seq_len (int): Maximum sequence length to pre-cache if your implementation does that.
        q_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the Q projection
        k_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the K projection
        v_proj_weight (Float[Tensor, "d_k d_in"]): Weights for the V projection
        o_proj_weight (Float[Tensor, "d_model d_v"]): Weights for the output projection

        d_model = d_in is the embedding size
        d_k is d_model // num_heads
        d_v is d_model // num heads

        default dtype is float32, device is CPU
        """
        super().__init__()
        self.d_k = d_model // num_heads # head_size
        self.num_heads = num_heads
        self.d_model = d_model

        ''' Option 1: torch.cat inside or individual '''
        # Linear weights
        self.Wq = nn.Parameter(torch.empty(d_model, d_model))
        self.Wk = nn.Parameter(torch.empty(d_model, d_model))
        self.Wv = nn.Parameter(torch.empty(d_model, d_model))
        self.Wo = nn.Parameter(torch.empty(d_model, d_model))

        # Weight initialization, mean = 0, std = 2/(in+out), truncated at [−3σ, 3σ].
        var = 2.0 / (d_model + d_model)
        std = math.sqrt(var)
        nn.init.trunc_normal_(self.Wq, mean=0.0, std=std, a=-3*std, b=3*std)
        nn.init.trunc_normal_(self.Wk, mean=0.0, std=std, a=-3*std, b=3*std)
        nn.init.trunc_normal_(self.Wv, mean=0.0, std=std, a=-3*std, b=3*std)
        nn.init.trunc_normal_(self.Wo, mean=0.0, std=std, a=-3*std, b=3*std)
        
        ''' Option 2: torch.cat outside '''
        # # direct Parameter definition (no Linear class)
        # self.qkv_weight = nn.Parameter(torch.empty(3 * d_model, d_model))
        # self.o_weight = nn.Parameter(torch.empty(d_model, d_model))

        # std = (2/(d_model + d_model))**0.5
        # nn.init.trunc_normal_(self.qkv_weight, mean=0.0, std=std, a=-3*std, b=3*std)
        # nn.init.trunc_normal_(self.o_weight, mean=0.0, std=std, a=-3*std, b=3*std)

    def forward(self, in_features):
        '''
        in_features: (Float[Tensor, "... sequence_length d_in"]): Tensor to run your implementation on.

        Return: Float[Tensor, " ... sequence_length d_out"]: Tensor with the output of running your optimized,
        batched multi-headed attention implementation with the given QKV projection weights and input features.
        '''

        '''Option 1: torch.cat outside'''
        # qkv = einsum(in_features, self.qkv_weight, "... d_in, out d_in -> ... out")
        # # qkv = self.qkv_proj(in_features)  # (..., sequence_length, 3*d_model)
        # Q, K, V = qkv.split(self.d_model, dim=-1)  # (..., T, d_model) x 3
        
        '''Option 2: torch.cat inside'''
        W_qkv = torch.cat((self.Wq, self.Wk, self.Wv), dim=0) 
        Wx_qkv = einsum(W_qkv, in_features, "d_out d_in, ... d_in -> ... d_out")
        ''' Making w_qkv (d_in d_out) is wrong because it's given (d_out d_in)'''
        # W_qkv = torch.cat((self.Wq, self.Wk, self.Wv), dim=1)  
        # Wx_qkv = einsum(W_qkv, in_features, "d_in d_out, ... d_in -> ... d_out")
        Q, K, V = Wx_qkv.chunk(3, dim=-1) # Shape: ... sequence_length d_model

        '''Option 3: Individually '''
        # Weight is defined as d_out d_in
        # NOTE: einsum comment's must match, else bug happens
        # Q = einsum(in_features, self.Wq, "... seq_len d_in, d_out d_in -> ... seq_len d_out")
        # K = einsum(in_features, self.Wk, "... seq_len d_in, d_out d_in -> ... seq_len d_out")
        # V = einsum(in_features, self.Wv, "... seq_len d_in, d_out d_in -> ... seq_len d_out")

        ''' Rearrangement '''
        # # Reshape: ... (batch, seq_len) num_heads, d_k 
        # Q = Q.reshape(*Q.shape[:-1], self.num_heads, self.d_k) 
        # K = K.reshape(*K.shape[:-1], self.num_heads, self.d_k) 
        # V = V.reshape(*V.shape[:-1], self.num_heads, self.d_k)

        # # Rearrange: ... (batch), num_heads, sequence_length, d_k
        # Q = rearrange(Q, "... seq_len num_heads d_k -> ... num_heads seq_len d_k")
        # K = rearrange(K, "... seq_len num_heads d_k -> ... num_heads seq_len d_k")
        # V = rearrange(V, "... seq_len num_heads d_k -> ... num_heads seq_len d_k")

        Q = rearrange(Q, "... seq_len (num_heads d_k) -> ... num_heads seq_len d_k", num_heads=self.num_heads, d_k=self.d_k)
        K = rearrange(K, "... seq_len (num_heads d_k) -> ... num_heads seq_len d_k", num_heads=self.num_heads, d_k=self.d_k)
        V = rearrange(V, "... seq_len (num_heads d_k) -> ... num_heads seq_len d_k", num_heads=self.num_heads, d_k=self.d_k)


        # Dynamic causal mask (NOTE: Static causal mask is created on init)
        seq_len = in_features.shape[-2]
        # diagonal = 0 (main diagonal)
        # diagonal = 1 (just above main diagonal) for causal mask
        causal_mask = ~torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1)
        # causal_mask = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool))
        causal_mask = causal_mask[None, None, :, :]  # [1, 1, seq, seq]

        scaled_attention = Scaled_attention()
        '''
        scaled_attention function:
        NOTE: queries, key and values = sequence_length | d_v = d_model
        Q: Float[Tensor, " ... queries d_k"],
        K: Float[Tensor, " ... keys d_k"],
        V: Float[Tensor, " ... values d_v"],
        mask: Bool[Tensor, " ... queries keys"] 
        Return: Float[Tensor, " ... queries d_v"]:
        '''
        attention = scaled_attention(Q, K, V, causal_mask) # ... (batch, num_heads) sequence_length d_k
        # Combine num_head d_k
        attention = rearrange(attention, "... num_heads seq_len d_k -> ... seq_len (num_heads d_k)")
        # att = att.reshape(*att.shape[:-2], self.d_model)
          
        #### This is correct
        # out = einsum(attention, self.o_weight, "... d_in, d_out d_in -> ... d_out")
        # out = einsum(attention, self.o_weight, "... d_in, d_model d_in -> ... d_model")
        out = einsum(attention, self.Wo, "... d_in, d_out d_in -> ... d_out")
        # out = self.o_proj(attention)
        
        #### This is wrong
        # out = einsum(attention, self.o_weight, "... d_model, d_in d_model -> ... d_model")
        # out = einsum(attention, self.o_weight, "d_model d_model, ... seq_len d_model -> ... seq_len d_model")
        return out


# cd /mnt/c/Users/User/Desktop/cs336/assignment1-basics-main
# uv run python cs336_basics/scaled_attention.py
# uv run pytest tests/ -k test_multihead_self_attention