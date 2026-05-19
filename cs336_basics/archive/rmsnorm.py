import torch
import torch.nn as nn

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
        self.W = nn.Parameter(torch.empty(d_model, device=device, dtype=dtype))
        # self.gain = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        '''Process an input tensor of shape (batch_size, sequence_length, d_model)
        and return a tensor of the same shape. '''
        # Analogy: maybe not 100% correct but whatever
        # batch size is the number of sentences
        # sequence_length is the number of words in a sentence
        # d_model is the size of embeddings 

        ''' upcast your input to torch.float32 to prevent overflow when you square the input. '''
        in_dtype = x.dtype
        x = x.to(torch.float32)
        
        # batch_size, sequence_length
        rms = torch.sqrt( 1/self.d_model * torch.sum(torch.square(x) + self.eps, dim=-1) )
        # batch_size, sequence_length, 1
        rms = rms.unsqueeze(-1) 
        result = x / rms * self.W
        return result.to(in_dtype)


# cd /mnt/c/Users/User/Desktop/cs336/assignment1-basics-main
# uv run python cs336_basics/embed.py
# uv run pytest tests/ -k test_rmsnorm