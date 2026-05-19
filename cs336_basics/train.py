import torch
from jaxtyping import Float, Int, Bool
from torch import Tensor
import numpy as np
import numpy.typing as npt

from .layers import Transformer_lm
from .tokenizer import Tokenizer
import mmap # For loading txt file

from collections.abc import Callable, Iterable
from typing import Optional
import math

# uv run pytest tests/ -k test_cross_entropy
def cross_entropy(
    inputs: Float[Tensor, " batch_size vocab_size"], targets: Int[Tensor, " batch_size"]
) -> Float[Tensor, ""]:
    pass
    # Given vocab size = 4
    # Example: 0 = <A>, 1 = <B>, 2 = <C>, 3 = <D>
    # 2 inputs/logits example: 
    # o₁ = [1.0, 0.0, 2.0, -1.0]
    # o₂ = [0.2, 1.5, 0.1, -0.3]
    # 2 targets example: [2, 1]
    # Return: Scalar

    # Loss = -log(sum(e^j)) + e^x
    # Derivation: -log(sum(e^(j-c)) + e^c) + e^(x)
    # Term_1: -log(sum(e^(j-c)) + log(e^c) = -log(sum(e^(j-c)) + c

    # Subtract the largest element for numerical stability
    # torch.max returns tuple (values, indices)
    x_max = torch.max(inputs, dim=1, keepdim=True)[0] # batch_size, 1

    # e^(x-c)
    x_exp = torch.exp(inputs - x_max) # batch_size vocab_size

    # log(e^(x-c)) + log(e^c) = log(sum(e^(j-c)) + c
    x_exp_sum_log = torch.log(torch.sum(x_exp, dim=1)) + x_max.squeeze(1) # batch_size

    # Gets inputs shape for torch.arange
    batch_size = inputs.shape[0]
    batch_idx = torch.arange(batch_size)
    x_targets = inputs[batch_idx, targets] # batch_size

    # Cross entropy
    x_div = x_exp_sum_log - x_targets # batch_size
    loss = torch.sum(x_div) / batch_size

    return loss


def perplexity(loss):
    '''
Vocabulary size = 10
Probability of correct token = 0.1
Cross-entropy = −log⁡(0.1)≈2.30
Perplexity = e^2.30=10
Model is as confused as choosing uniformly among 10 tokens.
    '''
    return torch.exp(loss)

# Given Example
class SGD(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"lr": lr}
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"] # Get the learning rate

            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p] # Get state associated with p.
                t = state.get("t", 0) # Get iteration number from the state, or initial value.
                grad = p.grad.data # Get the gradient of loss with respect to p.
                p.data -= lr / math.sqrt(t + 1) * grad # Update weight tensor in-place.
                state["t"] = t + 1 # Increment iteration number.

        return loss

# uv run pytest tests/ -k test_adamw
# TODO: Accounting
class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, weight_decay=0.01, betas=(0.9, 0.999), eps=1e-8):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        # Defaults is self.param_groups
        defaults = {"lr": lr, "weight_decay": weight_decay, "betas":betas, "eps": eps}
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"] # Get the learning rate
            beta1, beta2 = group["betas"]
            weight_decay = group["weight_decay"]
            eps = group["eps"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p] # Get state associated with p.

                # ---- initialize state ----
                if len(state) == 0:
                    state["m"] = torch.zeros_like(p.data)
                    state["v"] = torch.zeros_like(p.data)

                t = state.get("t", 1) # Get iteration number from the state, or initial value.
                grad = p.grad.data # Get the gradient of loss with respect to p.

                m, v = state["m"], state["v"]

                # ---- Adam moments (In-place update)----
                # m.mul_(beta1).add_(grad, alpha=1 - beta1)
                # v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                # ---- Adam moments (Out-place update)----
                # Update the first moment estimate
                m = beta1 * m + (1 - beta1)*grad 
                # Update the second moment estimate
                v = beta2 * v + (1 - beta2)*grad**2 
                state["m"], state["v"] = m, v

                # Compute adjusted α for iteration t
                adj_lr = lr * math.sqrt(1-beta2**t) / (1 - beta1**t)
                # Update the parameters
                p.data  = p.data - adj_lr * state["m"] / (torch.sqrt(state["v"]) + eps) 
                # Apply weight decay, p.data is nn.Param weight
                p.data  = p.data - lr*weight_decay*p.data 

                state["t"] = t + 1 # Increment iteration number.

        return loss

# uv run pytest tests/ -k test_get_lr_cosine_schedule
def cosine_annealing(
    it: int,
    max_lr: float,
    min_lr: float,
    Tw: int,
    Tc: int,
):
    """
    Given the parameters of a cosine learning rate decay schedule (with linear
    warmup) and an iteration number, return the learning rate at the given
    iteration under the specified schedule.

    Args:
        it (int): Iteration number to get learning rate for.
        max_learning_rate (float): alpha_max, the maximum learning rate for
            cosine learning rate schedule (with warmup).
        min_learning_rate (float): alpha_min, the minimum / final learning rate for
            the cosine learning rate schedule (with warmup).
        warmup_iters (int): T_w, the number of iterations to linearly warm-up
            the learning rate.
        cosine_cycle_iters (int): T_c, the number of cosine annealing iterations.

    Returns:
        Learning rate at the given iteration under the specified schedule.
    """
    if it < Tw:
        lr = it/Tw * max_lr
    if Tw <= it <= Tc:
        lr = min_lr + 0.5*(1 + math.cos( (it-Tw)/(Tc-Tw)*math.pi) ) * (max_lr-min_lr)
    if it > Tc:
        lr = min_lr
    return lr

# uv run pytest tests/ -k test_gradient_clipping
def gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float) -> None:
    total_norm_grad = 0.0
    for param in parameters:
        if param.grad is not None:
            total_norm_grad += torch.sum(param.grad.data**2) 
    
    total_norm_grad = torch.sqrt(total_norm_grad)

    clip_coeff = max_l2_norm / (total_norm_grad + 1e-6)
    # If total_norm_grad > max_l2_norm, coeff < 1
    if clip_coeff < 1:
        for param in parameters:
            if param.grad is not None:
                # param.grad.data *= clip_coeff
                param.grad.data.mul_(clip_coeff)

# uv run pytest tests/ -k test_get_batch
def data_loading(
    dataset: npt.NDArray, batch_size: int, context_length: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    '''
    Write a function that takes a numpy array x (integer array with token IDs), a
    batch_size, a context_length and a PyTorch device string (e.g., 'cpu' or 'cuda:0'), and returns
    a pair of tensors: the sampled input sequences and the corresponding next-token targets. Both 
    tensors should have shape (batch_size, context_length) containing token IDs, and both should be
    placed on the requested device.
    '''
    # Minimum dataset length is c + 1
    # Example: 10 - (5 + 1) = 4
    min_length =  len(dataset) - (context_length + 1)

    # Let's say context_length is 9, 9+1 = 10. So min_length >= 0
    assert min_length >= 0, "Dataset too short for the given context_length"

    # np.random.randint(0, 4) means gives number 0 to 3.
    # maximum start number should be min_length+1
    # +1 is because min_length is exclusive
    # Example: np.random.randint(0, 10) returns 0 to 9
    start = np.random.randint(0, min_length+1, size=batch_size)

    # Example dataset is [0,1,2,3,4,5,6,7,8,9]
    # Context length is 5
    # Offset is [0,1,2,3,4]
    offsets = np.arange(context_length)  # shape: (context_length,)
    # idx is [0,1,2,3,4] * batch_size
    idx = start[:, None] + offsets[None, :]  # shape: (batch_size, context_length)    

    # Index into dataset to get input and target sequences
    x = torch.tensor(dataset[idx], device=device)          # inputs
    y = torch.tensor(dataset[idx + 1], device=device)      # targets (shifted by 1)
    
    return x, y

# uv run pytest tests/ -k test_checkpointing
def save_checkpoint(model, optimizer, iteration, out):
    '''
    model: torch.nn.Module
    optimizer: torch.optim.Optimizer
    iteration: int
    out: str | os.PathLike | typing.BinaryIO | typing.IO[bytes]
    '''
    torch.save({
    'model_state': model.state_dict(),
    'optimizer_state': optimizer.state_dict(),
    'iteration': iteration  
    }, out)

# uv run pytest tests/ -k test_checkpointing
def load_checkpoint(src, model, optimizer):
    '''
    This function expects the following parameters:
        src: str | os.PathLike | typing.BinaryIO | typing.IO[bytes]
        model: torch.nn.Module
        optimizer: torch.optim.Optimizer
    Returns:
        int: the previously-serialized number of iterations.
    '''
    checkpoint = torch.load(src)
    model.load_state_dict(checkpoint['model_state'])
    optimizer.load_state_dict(checkpoint['optimizer_state'])
    
    return checkpoint['iteration']

# TODO: Implement loading ckpt_path 
def training_together(model, optimizer, tokenizer, dataset, ckpt_path, device, dtype):
    '''
    • Ability to configure and control the various model and optimizer hyperparameters.
    • Memory-efficient loading of training and validation large datasets with np.memmap.
    • Serializing checkpoints to a user-provided path.
    • Periodically logging training and validation performance (e.g., to console and/or an external
    service like Weights and Biases)
    '''
    # Model with device and dtype
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # dtype = torch.float32
    # def __init__(self, vocab_size, context_length, d_model, num_layers, num_heads, d_ff, rope_theta, device=None, dtype=None):
    # vocab_size = 10000 # 10000
    # context_length = 256 # 256
    # model = Transformer_lm(vocab_size, context_length, 512, 4, 16, 1344, 10000, device=device, dtype=dtype)

    # Tokenizer
    # special_tokens = ["<|endoftext|>"]
    # tokenizer = Tokenizer.from_files("save/yaml1.yaml", special_tokens)

    # TODO: .txt to .dat (DONE)
    # data/TinyStoriesV2-GPT4-valid.txt
    # data/test.txt
    # with open("data/TinyStoriesV2-GPT4-valid.txt", "r") as f:
    #     # Memory-map the file
    #     mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    #     # Iterate line by line
    #     # mm_iter = iter(mm.readline, b'') # bytes
    #     text_iter = (line.decode('utf-8') for line in iter(mm.readline, b'')) # string
    #     token_ids = list(tokenizer.encode_iterable(text_iter))
    #     np_memmap = np.memmap("data/test.dat", dtype=np.int32, mode="w+", shape=(len(token_ids),))
    #     np_memmap[:] = token_ids 
    #     np_memmap.flush()

    batch_size = 32
    steps = 200
    model = Transformer_lm(vocab_size, context_length, 512, 4, 16, 1344, 10000, device=device, dtype=dtype)
    opt = optimizer
    for step in range(steps):
        # Learning rate and optimizer
        lr = cosine_annealing(step, 10e-4, 2.5e-4, steps*0.1, steps*0.9)
        
        for param_group in opt.param_groups:
            param_group["lr"] = lr

        x, y = data_loading(dataset, batch_size, context_length, device)
        opt.zero_grad()
        logits = model(x)
        # batch_size, seq_len, vocab_size = logits.shape
        B, T, V = logits.shape
        # TODO: Find out why y.shape is 2*16 | logits.shape is 2*16, 10000
        # print(logits.shape, y.shape)
        loss = cross_entropy(logits.view(B*T, V), y.view(B*T))

        if step % 10 == 0:
            print("step: ", step)
            print("lr: ", lr)
            print(loss.cpu().item())

        # Gradient clipping must be done after loss.backward() but before optimizer.step():
        loss.backward()
        gradient_clipping(model.parameters(), 1.0)
        opt.step()

        # if step % 50 == 0:
        #     pass
        #     save_checkpoint(model, opt, step, "model/ckpt2")

# TODO: Check in a toy example
def decoding(tokenizer, model, prompt, special_tokens, device, temp=1, top_p=0.8, max_tokens=10):
    model.eval()
    num_tokens = 0
    token = torch.tensor(tokenizer.encode(prompt), device=device)
    while True:
        # token = torch.tensor(tokenizer.encode(prompt), device=device) # To check if the model decoding is correct or not

        # batch_size, seq_len, vocab_size = logits.shape
        with torch.no_grad():
            logits = model(token) 

        # Get last row of seq_len (1D-array if batch_size = 1)
        # Only care about last t token to generate t+1 token
        v = logits[:, -1, :]

        # Softmax equation + numerical stability
        v_scaled = v / temp
        # v_exp = torch.exp(v_scaled - v_scaled.max(dim=-1).values)
        # p = v_exp / v_exp.sum(dim=-1)
        p = torch.softmax(v_scaled, dim=-1)

        # Sort p descendingly
        sorted_p, indices = torch.sort(p, dim=-1 ,descending=True)
        
        ##### Sum p until top_p and set all index+1 after to 0
        #### METHOD 1: FOR LOOP (Slow, easier)
        # sum_p = 0
        # for i, sp in enumerate(sorted_p):
        #     sum_p += sp
        #     if sum_p >= top_p:
        #         top_i = i
        #         break
        
        # # Set p's indices after top_i+1 to 0
        # p[indices[top_i+1:]] = 0

        #### METHOD 2: Using tensor operations (loop in C++ (CPU) / CUDA (GPU))
        cumsum = torch.cumsum(sorted_p, dim=-1)
        mask = cumsum > top_p
        # shift the mask right by one position
        mask[1:] = mask[:-1].clone()
        # First highest probability logit is always selected
        mask[0] = False
        # Apply mask
        p[indices[mask]] = 0

        # Normalize probabiltiies (if use multinomial no need)
        # normalized_p = p / torch.sum(p)

        # Get one index based on their probabilities
        next_token = torch.multinomial(p.squeeze(), num_samples=1)

        print(token)
        print(next_token)

        # Append next_x to prompt (x)
        token = torch.cat([token, next_token])

        # If max_token, break
        num_tokens = num_tokens + 1
        print(num_tokens)
        if max_tokens is not None and num_tokens >= max_tokens:
            break

        # If generated token is special_token, break the loop
        if next_token in special_tokens:
            break
    
    # Return decoded sentence
    return tokenizer.decode(token.tolist())
        
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32
    # def __init__(self, vocab_size, context_length, d_model, num_layers, num_heads, d_ff, rope_theta, device=None, dtype=None):
    vocab_size = 10000 # 10000
    context_length = 256 # 256
    model = Transformer_lm(vocab_size, context_length, 512, 4, 16, 1344, 10000, device=device, dtype=dtype)
    optimizer = AdamW(model.parameters(), lr=5e-4)
    special_tokens = ["<|endoftext|>"]
    tokenizer = Tokenizer.from_files("save/yaml1.yaml", special_tokens)
    dataset = np.memmap("data/test.dat", dtype=np.int32, mode="r")
    # print(dataset.shape, len(dataset))
    ckpt_path = None # src

    # TODO: Recheck / clean this function
    # training_together(model, optimizer, tokenizer, dataset, ckpt_path=None, device=device, dtype=dtype)

    src = "model/ckpt1"
    # TODO: Load model (DONE)
    iteration = load_checkpoint(src, model, optimizer)
    print(iteration)

    # TODO: Generate/Decode from model  (DONE)
    # def decoding(tokenizer, model, prompt, special_tokens, temp=1, top_p=0.8, max_tokens=10):
    # return prompt + generated
    prompt = "I am a cat"
    decodings = decoding(tokenizer, model, prompt, special_tokens, device)
    print(decodings)







# if __name__ == "__main__":
#     # Model with device and dtype
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     dtype = torch.float32
#     # def __init__(self, vocab_size, context_length, d_model, num_layers, num_heads, d_ff, rope_theta, device=None, dtype=None):
#     vocab_size = 10000 # 10000
#     context_length = 256 # 256
#     # model = Transformer_lm(vocab_size, context_length, 512, 4, 16, 1344, 10000, device=device, dtype=dtype)

#     # Tokenizer
#     special_tokens = ["<|endoftext|>"]
#     tokenizer = Tokenizer.from_files("save/yaml1.yaml", special_tokens)

#     # TODO: .txt to .dat (DONE)
#     # data/TinyStoriesV2-GPT4-valid.txt
#     # data/test.txt
#     # with open("data/TinyStoriesV2-GPT4-valid.txt", "r") as f:
#     #     # Memory-map the file
#     #     mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
#     #     # Iterate line by line
#     #     # mm_iter = iter(mm.readline, b'') # bytes
#     #     text_iter = (line.decode('utf-8') for line in iter(mm.readline, b'')) # string
#     #     token_ids = list(tokenizer.encode_iterable(text_iter))
#     #     np_memmap = np.memmap("data/test.dat", dtype=np.int32, mode="w+", shape=(len(token_ids),))
#     #     np_memmap[:] = token_ids 
#     #     np_memmap.flush()

#     # TODO: How to put into data_loading lazily?
#     # Ans: Compare and read data_loading function

#     dataset = np.memmap("data/test.dat", dtype=np.int32, mode="r")
#     print(dataset.shape, len(dataset))

#     batch_size = 32
#     steps = 201
#     model = Transformer_lm(vocab_size, context_length, 512, 4, 16, 1344, 10000, device=device, dtype=dtype)
#     for step in range(steps):
#         # Learning rate and optimizer
#         lr = cosine_annealing(step, 10e-4, 2.5e-4, steps*0.1, steps*0.9)
        
#         opt = AdamW(model.parameters(), lr=lr)
#         for param_group in opt.param_groups:
#             param_group["lr"] = lr

#         x, y = data_loading(dataset, batch_size, context_length, device)
#         opt.zero_grad()
#         logits = model(x)
#         # batch_size, seq_len, vocab_size = logits.shape
#         B, T, V = logits.shape
#         # TODO: Find out why y.shape is 2*16 | logits.shape is 2*16, 10000
#         # print(logits.shape, y.shape)
#         loss = cross_entropy(logits.view(B*T, V), y.view(B*T))

#         if step % 10 == 0:
#             print("step: ", step)
#             print("lr: ", lr)
#             print(loss.cpu().item())

#         # Gradient clipping must be done after loss.backward() but before optimizer.step():
#         loss.backward()
#         gradient_clipping(model.parameters(), 1.0)
#         opt.step()

#         # if step % 50 == 0:
#         #     pass
#         #     save_checkpoint(model, opt, step, "model/ckpt2")

# if __name__ == "__main__":
#     weights = torch.nn.Parameter(5 * torch.randn((10, 10)))
#     lrs = [1, 1e1, 1e2, 1e3]
#     for lr in lrs:
#         print("lr: ", lr)
#         opt = SGD([weights], lr=lr)
#         # opt = AdamW([weights], lr=lr)
#         for t in range(10):
#             opt.zero_grad() # Reset the gradients for all learnable parameters.
#             loss = (weights**2).mean() # Compute a scalar loss value.
#             print(loss.cpu().item())
#             loss.backward() # Run backward pass, which computes gradients.
#             opt.step() # Run optimizer step.


# --------------------------------------------------
# --------------------------------------------------
# --------------------------------------------------


# cd /mnt/c/Users/User/Desktop/cs336/assignment1-basics-main
# uv run python cs336_basics/train.py # don't use this
# uv run -m cs336_basics.train
# uv run pytest tests/ -k  "name"