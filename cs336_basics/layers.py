import torch
from torch import nn
from einops import einsum, rearrange
import einx
import math
from jaxtyping import Float, Int, Bool
from torch import Tensor
# from .softmax import Softmax
# from .scaled_attention import Scaled_attention


# uv run pytest tests/ -k test_linear
class Linear(nn.Module):
    """
    Linear transformation module
    This function should accept the following parameters:
    in_features: int final dimension of the input
    out_features: int final dimension of the output
    device:  Device to store the parameters on
    dtype:  Data type of the parameters
    """

    def __init__(
        self, in_features: int, out_features: int, device: torch.device | None = None, dtype: torch.dtype | None = None
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty((out_features, in_features), device=device, dtype=dtype))
        variance = 2 / (in_features + out_features)
        std = math.sqrt(variance)
        nn.init.trunc_normal_(self.weight, mean=0.0, std=std, a=-3 * std, b=3 * std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the linear layer
        :param x: Input tensor of shape (batch_size, in_features)
        :return: Output tensor of shape (batch_size, out_features)
        """
        return einsum(x, self.weight, "... d_in, d_out d_in -> ... d_out")


# uv run pytest tests/ -k test_embedding
class Embedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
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
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim, device=device, dtype=dtype))

        # Weight initialization, mean = 0, std = 1, truncated at [−3, 3].
        nn.init.trunc_normal_(self.weight, mean=0.0, std=1, a=-3, b=3)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        '''Lookup the embedding vectors for the given token IDs. '''
        # Input: token_ids: (batch_size, num_embeddings)
        # Output: (batch_size, num_embeddings, d_model)

        # Example: token_ids: [[0, 1], [1, 0]], shape [2, 2]
        # self.W[[[0, 1], [1, 0]]] = [ [[0.1, 0.2], [0.3, 0.4]], [[0.3, 0.4], [0.1, 0.2]] ] -> shape [2, 2, 2]
        return self.weight[token_ids]

# uv run pytest tests/ -k test_rmsnorm
class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        """
        d_model: int Hidden dimension of the model
        eps: float = 1e-5 Epsilon value for numerical stability
        device: torch.device | None = None Device to store the parameters on
        dtype: torch.dtype | None = None Data type of the parameters
        """
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.weight = nn.Parameter(torch.empty(d_model, device=device, dtype=dtype))
        # self.weight = Linear() # Wrong


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        '''Process an input tensor of shape (batch_size, sequence_length, d_model)
        and return a tensor of the same shape. '''

        ''' upcast your input to torch.float32 to prevent overflow when you square the input. '''
        in_dtype = x.dtype
        x = x.to(torch.float32)
        
        # batch_size, sequence_length
        rms = torch.sqrt( 1/self.d_model * torch.sum(torch.square(x) + self.eps, dim=-1) )
        # batch_size, sequence_length, 1
        rms = rms.unsqueeze(-1) 
        result = x / rms * self.weight
        return result.to(in_dtype)

# uv run pytest tests/ -k test_swiglu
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

        # Linear(in, out)
        # self.w1 = nn.Parameter(torch.empty(d_ff, d_model, device=device, dtype=dtype))
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        
        # self.w2 = nn.Parameter(torch.empty(d_model, d_ff, device=device, dtype=dtype))
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)

        # self.w3 = nn.Parameter(torch.empty(d_ff, d_model, device=device, dtype=dtype))
        self.w3 = Linear(d_model, d_ff, device=device, dtype=dtype)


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

        # wx_1 = einsum(self.w1, x, "d_ff d_model, ... d_model -> ... d_ff ")
        wx_1 = self.w1(x)

        silu = wx_1 * torch.sigmoid(wx_1)

        # wx_3 = einsum(self.w3, x, "d_ff d_model, ... d_model -> ... d_ff ")
        wx_3 = self.w3(x)

        # result = einsum(self.w2, silu * wx_3, "d_model d_ff, ... d_ff -> ... d_model")
        result = self.w2(silu*wx_3)

        return result


# uv run pytest tests/ -k test_rope
class RoPE(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None, dtype=None):
        """
        theta: float Θ value for the RoPE
        d_k: int dimension of query and key vectors
        max_seq_len: int Maximum sequence length that will be inputted
        device: torch.device | None = None Device to store the buffer on
        """
        super().__init__()

        k = torch.arange(d_k // 2, device=device, dtype=dtype).unsqueeze(0)  # (1, d_k//2)
        i = torch.arange(max_seq_len, device=device, dtype=dtype).unsqueeze(1)  # (max_seq_len, 1)
        # k = torch.arange(d_k // 2, dtype=torch.float32, device=device).unsqueeze(0)
        # i = torch.arange(max_seq_len, dtype=torch.float32, device=device).unsqueeze(1)

        # Formula is angle = i / theta^[(2k-2)/d]
        # Where, k = {1, ... , d_k // 2}, i = {1, ... , max_seq_len} 
        angle = i / (theta ** (2 * k / d_k)) # shape (max_seq_len, d_k//2)    
    
        
        # Lastly, R(angle) = [cos(a) -sin(a), sin(a) cos(a)]
        # table shape is (max_seq_len, d_k//2) 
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
    

# uv run pytest tests/ -k test_softmax_matches_pytorch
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

# uv run pytest tests/ -k test_4d_scaled_dot_product_attention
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
            mask = mask.to(scores.device)
            scores = scores.masked_fill(~mask, float('-inf'))

        # return softmax(in_features, dim)
        softmax = Softmax()
        out = einsum(softmax(scores / math.sqrt(d_k), dim=-1), V, "... queries key, ... key d_v -> ... queries d_v")

        return out
    
# uv run pytest tests/ -k test_multihead_self_attention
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

        ''' Option 1: Use Linear()'''
        self.q_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.output_proj = Linear(d_model, d_model, device=device, dtype=dtype)

        ''' Option 2: torch.cat inside or individual '''
        # # Linear weights
        # self.Wq = nn.Parameter(torch.empty(d_model, d_model))
        # self.Wk = nn.Parameter(torch.empty(d_model, d_model))
        # self.Wv = nn.Parameter(torch.empty(d_model, d_model))
        # self.Wo = nn.Parameter(torch.empty(d_model, d_model))

        # # Weight initialization, mean = 0, std = 2/(in+out), truncated at [−3σ, 3σ].
        # var = 2.0 / (d_model + d_model)
        # std = math.sqrt(var)
        # nn.init.trunc_normal_(self.Wq, mean=0.0, std=std, a=-3*std, b=3*std)
        # nn.init.trunc_normal_(self.Wk, mean=0.0, std=std, a=-3*std, b=3*std)
        # nn.init.trunc_normal_(self.Wv, mean=0.0, std=std, a=-3*std, b=3*std)
        # nn.init.trunc_normal_(self.Wo, mean=0.0, std=std, a=-3*std, b=3*std)
        
        ''' Option 3: torch.cat outside '''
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
        W_qkv = torch.cat((self.q_proj.weight, self.k_proj.weight, self.v_proj.weight), dim=0) 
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
        # out = einsum(attention, self.Wo, "... d_in, d_out d_in -> ... d_out")
        out = self.output_proj(attention)
        
        #### This is wrong
        # out = einsum(attention, self.o_weight, "... d_model, d_in d_model -> ... d_model")
        # out = einsum(attention, self.o_weight, "d_model d_model, ... seq_len d_model -> ... seq_len d_model")
        return out


# uv run pytest tests/ -k test_multihead_self_attention
class Multihead_attention_rope(nn.Module):
    def __init__(self, theta, d_model, num_heads, max_seq_len, device=None, dtype=None):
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
        self.theta = theta
        self.d_k = d_model // num_heads # head_size
        self.num_heads = num_heads
        self.d_model = d_model

        ''' Option 1: torch.cat inside or individual '''
        # Linear weights
        self.q_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.output_proj = Linear(d_model, d_model, device=device, dtype=dtype)

        # Static causal mask 
        self.causal_mask = ~torch.triu(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool), diagonal=1)

        # RoPE
        self.rope = RoPE(theta, self.d_k, max_seq_len, device=device, dtype=dtype)

    def forward(self, in_features, token_positions = None):
        '''
        in_features: (Float[Tensor, "... sequence_length d_in"]): Tensor to run your implementation on.
        token_positions: None -> Keep original positions

        Return: Float[Tensor, " ... sequence_length d_out"]: Tensor with the output of running your optimized,
        batched multi-headed attention implementation with the given QKV projection weights and input features.

        RoPE should be applied to the query and key vectors, but not the value vectors.
        The head dimension should be handled as a batch dimension, because in multi-head attention, attention is
        being applied independently for each head. This means that precisely the same RoPE rotation should be
        applied to the query and key vectors for each head.

        RoPE
        Input: tensor of shape (..., seq_len, d_k)
        Output: Same shape as input
        token_positions (Int[Tensor, " ... sequence_length"] | None): Optional tensor with the positions of the tokens
        '''
        *batch, seq_len, d_model = in_features.shape

        '''Option 2: torch.cat inside'''
        W_qkv = torch.cat((self.q_proj.weight, self.k_proj.weight, self.v_proj.weight), dim=0) 
        Wx_qkv = einsum(W_qkv, in_features, "d_out d_in, ... d_in -> ... d_out")
        Q, K, V = Wx_qkv.chunk(3, dim=-1) # Shape: ... sequence_length d_model

        Q = rearrange(Q, "... seq_len (num_heads d_k) -> ... num_heads seq_len d_k", num_heads=self.num_heads, d_k=self.d_k)
        K = rearrange(K, "... seq_len (num_heads d_k) -> ... num_heads seq_len d_k", num_heads=self.num_heads, d_k=self.d_k)
        V = rearrange(V, "... seq_len (num_heads d_k) -> ... num_heads seq_len d_k", num_heads=self.num_heads, d_k=self.d_k)

        # input tensor of shape (..., seq_len, d_k)
        # sin/cos table is (max_seq_len, d_k//2)
        # token_positions is (..., seq_len)
        if token_positions is None:
            token_positions = torch.arange(seq_len, device=in_features.device)
            token_positions = einx.rearrange("seq -> batch... seq", token_positions, batch=[1] * len(batch))
        
        # Apply rope to Q and K
        Q = self.rope(Q, token_positions)
        K = self.rope(K, token_positions)

        scaled_attention = Scaled_attention()
        causal_mask = self.causal_mask[None, None, :seq_len, :seq_len]  # [1, 1, seq, seq]    
        attention = scaled_attention(Q, K, V, causal_mask) # ... (batch, num_heads) sequence_length d_k
        # Combine num_head d_k
        attention = rearrange(attention, "... num_heads seq_len d_k -> ... seq_len (num_heads d_k)")
          
        out = self.output_proj(attention)

        return out

# uv run pytest tests/ -k test_transformer_block
class Transformer_block(nn.Module):
    def __init__(self, theta, d_model, num_heads, d_ff, max_seq_len, device=None, dtype=None):
        '''
        d_model (int): The dimensionality of the Transformer block input.
        num_heads (int): Number of heads to use in multi-headed attention. `d_model` must be
        evenly divisible by `num_heads`.
        d_ff (int): Dimensionality of the feed-forward inner layer.
        max_seq_len (int): Maximum sequence length to pre-cache if your implementation does that.
        theta (float): RoPE parameter.

        The keys of this dictionary are:
            - `attn.q_proj.weight`
                The query projections for all `num_heads` attention heads.
                Shape is (d_model, d_model).
                The rows are ordered by matrices of shape (num_heads, d_k),
                so `attn.q_proj.weight == torch.cat([q_heads.0.weight, ..., q_heads.N.weight], dim=0)`.
            - `attn.k_proj.weight`
                The key projections for all `num_heads` attention heads.
                Shape is (d_model, d_model).
                The rows are ordered by matrices of shape (num_heads, d_k),
                so `attn.k_proj.weight == torch.cat([k_heads.0.weight, ..., k_heads.N.weight], dim=0)`.
            - `attn.v_proj.weight`
                The value projections for all `num_heads` attention heads.
                Shape is (d_model, d_model).
                The rows are ordered by matrices of shape (num_heads, d_v),
                so `attn.v_proj.weight == torch.cat([v_heads.0.weight, ..., v_heads.N.weight], dim=0)`.
            - `attn.output_proj.weight`
                Weight of the multi-head self-attention output projection
                Shape is (d_model, d_model).
            - `ln1.weight`
                Weights of affine transform for the first RMSNorm
                applied in the transformer block.
                Shape is (d_model,).
            - `ffn.w1.weight`
                Weight of the first linear transformation in the FFN.
                Shape is (d_model, d_ff).
            - `ffn.w2.weight`
                Weight of the second linear transformation in the FFN.
                Shape is (d_ff, d_model).
            - `ffn.w3.weight`
                Weight of the third linear transformation in the FFN.
                Shape is (d_model, d_ff).
            - `ln2.weight`
                Weights of affine transform for the second RMSNorm
                applied in the transformer block.
                Shape is (d_model,).
        '''
        super().__init__()
        # Initialize all the weights
        self.attn = Multihead_attention_rope(theta, d_model, num_heads, max_seq_len, device=device, dtype=dtype)
        self.ln1 = RMSNorm(d_model, device=device, dtype=dtype)
        self.ln2 = RMSNorm(d_model, device=device, dtype=dtype)
        self.ffn = SwiGLU(d_model, d_ff, device=device, dtype=dtype)
        
    
    def forward(self, in_features, token_positions = None):
        '''

        in_features: Float[Tensor, " batch sequence_length d_model"],
        -> Float[Tensor, " batch sequence_length d_model"]:

        RMSNorm, Multihead and SwiGLU returns the same shape
        '''
        y = in_features + self.attn(self.ln1(in_features), token_positions)
        out = y + self.ffn(self.ln2(y))
        return out

# uv run pytest tests/ -k test_transformer_lm
class Transformer_lm(nn.Module):
    def __init__(self, vocab_size, context_length, d_model, num_layers, num_heads, d_ff, rope_theta, device=None, dtype=None):
        '''
        vocab_size (int): The number of unique items in the output vocabulary to be predicted.
        context_length (int): The maximum number of tokens to process at once.
        d_model (int): The dimensionality of the model embeddings and sublayer outputs.
        num_layers (int): The number of Transformer layers to use.
        num_heads (int): Number of heads to use in multi-headed attention. `d_model` must be
            evenly divisible by `num_heads`.
        d_ff (int): Dimensionality of the feed-forward inner layer (section 3.3).
        rope_theta (float): The RoPE $\Theta$ parameter.

        weights (dict[str, Tensor]):
            State dict of our reference implementation. {num_layers} refers to an
            integer between `0` and `num_layers - 1` (the layer index).
            The keys of this dictionary are:
            - `token_embeddings.weight`
                Token embedding matrix. Shape is (vocab_size, d_model).
            - `layers.{num_layers}.attn.q_proj.weight`
                The query projections for all `num_heads` attention heads.
                Shape is (num_heads * (d_model / num_heads), d_model).
                The rows are ordered by matrices of shape (num_heads, d_k),
                so `attn.q_proj.weight == torch.cat([q_heads.0.weight, ..., q_heads.N.weight], dim=0)`.
            - `layers.{num_layers}.attn.k_proj.weight`
                The key projections for all `num_heads` attention heads.
                Shape is (num_heads * (d_model / num_heads), d_model).
                The rows are ordered by matrices of shape (num_heads, d_k),
                so `attn.k_proj.weight == torch.cat([k_heads.0.weight, ..., k_heads.N.weight], dim=0)`.
            - `layers.{num_layers}.attn.v_proj.weight`
                The value projections for all `num_heads` attention heads.
                Shape is (num_heads * (d_model / num_heads), d_model).
                The rows are ordered by matrices of shape (num_heads, d_v),
                so `attn.v_proj.weight == torch.cat([v_heads.0.weight, ..., v_heads.N.weight], dim=0)`.
            - `layers.{num_layers}.attn.output_proj.weight`
                Weight of the multi-head self-attention output projection
                Shape is ((d_model / num_heads) * num_heads, d_model).
            - `layers.{num_layers}.ln1.weight`
                Weights of affine transform for the first RMSNorm
                applied in the transformer block.
                Shape is (d_model,).
            - `layers.{num_layers}.ffn.w1.weight`
                Weight of the first linear transformation in the FFN.
                Shape is (d_model, d_ff).
            - `layers.{num_layers}.ffn.w2.weight`
                Weight of the second linear transformation in the FFN.
                Shape is (d_ff, d_model).
            - `layers.{num_layers}.ffn.w3.weight`
                Weight of the third linear transformation in the FFN.
                Shape is (d_model, d_ff).
            - `layers.{num_layers}.ln2.weight`
                Weights of affine transform for the second RMSNorm
                applied in the transformer block.
                Shape is (d_model,).
            - `ln_final.weight`
                Weights of affine transform for RMSNorm applied to the output of the final transformer block.
                Shape is (d_model, ).
            - `lm_head.weight`
                Weights of the language model output embedding.
                Shape is (vocab_size, d_model).
        '''
        super().__init__()
        '''
        class Embedding(nn.Module):
            def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
                """
                num_embeddings: int Size of the vocabulary
                embedding_dim: int Dimension of the embedding vectors, i.e., dmodel

                # Input:  (batch_size, num_embeddings)
                # Output: (batch_size, num_embeddings, d_model)
                """
        '''
        # Initialize all the weights
        self.token_embeddings = Embedding(vocab_size, d_model, device=device, dtype=dtype)
        
        #### This is wrong because this only gives one same block
        # block = Transformer_block(rope_theta, d_model, num_heads, d_ff, context_length)
        # self.layers = nn.ModuleList(block for _ in range(num_layers))

        # max_seq_len = context_length
        self.layers = nn.ModuleList(Transformer_block(rope_theta, d_model, num_heads, d_ff, context_length, device=device, dtype=dtype)
                                    for _ in range(num_layers))
        
        self.ln_final = RMSNorm(d_model, device=device, dtype=dtype)
        self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)
        self.softmax = Softmax()
        
    
    def forward(self, in_indices, token_positions = None):
        '''
        in_indices: Int[Tensor, " batch_size sequence_length"]

        seq_len: the number of tokens in your input
        vocab_size: total number of possible tokens in the vocabulary
        '''
        # (batch_size, seq_len, d_model)
        x = self.token_embeddings(in_indices)
        # (batch_size, seq_len, d_model)
        for layer in self.layers:
            x = layer(x, token_positions)
        # (batch_size, seq_len, d_model)
        x = self.ln_final(x)
        # (batch_size, seq_len, vocab_size)
        x = self.lm_head(x)
        # x = self.softmax(x)
        return x
        


# cd /mnt/c/Users/User/Desktop/cs336/assignment1-basics-main
# uv run python cs336_basics/"name".py
# uv run pytest tests/ -k  "name"