'''
This file contains the PyTorch implementation of Flash Attention 2 algorithm.

'''
#%% Imports:

import torch

#%% Global variables:

DEVICE = 'cuda' if torch.cuda.is_available() else 'mps' if torch.mps.is_available() else 'cpu'

#%% Utility functions:

def flash_attn_forward(Q, K, V, is_causal, Bq, Bk):
    '''
    Function to compute the forward pass of attention using tiling.

    Parameters
    ----------
    Q (B, Nq, d): tensor
        Query.
    K (B, Nk, d): tensor
        Key.
    V (B, Nk, d): tensor
        Value.
    is_causal: bool
        Causal attention if True.
    Bq: int
        Number of rows in query tiles.
    Bk: int
        Number of rows in key and value tiles.

    Returns
    -------
    O (B, Nq, d): tensor
        Attention.
    L (B, Nq): tensor
        Log-sum-exp values for softmax rows.

    Raises
    ------
    ValueError
        If Nq or Nk are not divisible by Bq or Bk, respectively.

    '''
    # Initialization:
    device, dtype = Q.device, Q.dtype
    B, Nq, d = Q.shape
    Nk = K.shape[-2]
    O, L = [], []

    # Error handling:
    if Nq % Bq > 0: raise ValueError(f"'Nq' not divisible by tile size 'Bq': Nq % Bq = {Nq % Bq}")
    if Nk % Bk > 0: raise ValueError(f"'Nk' not divisible by tile size 'Bk': Nk % Bk = {Nk % Bk}")
    if is_causal: raise NotImplementedError("Causal attention unavailable; use 'is_causal=False'.")

    # Number of tiles:
    Tq, Tk = Nq // Bq, Nk // Bk

    # Loop over row tiles of query matrix:
    for i in range(Tq):
        Qi = Q[..., i*Bq:(i+1)*Bq, :].to(torch.float32)         # (B, Bq, d)
        Oi = torch.zeros((B, Bq, d), device=device)
        li = torch.zeros((B, Bq), device=device)
        mi = torch.full((B, Bq), float('-inf'), device=device)

        # Loop over row tiles of key and value matrices:
        for j in range(Tk):
            Kj = K[..., j*Bk:(j+1)*Bk, :].to(torch.float32)     # (B, Bk, d)
            Vj = V[..., j*Bk:(j+1)*Bk, :].to(torch.float32)     # (B, Bk, d)
            Sij = Qi @ Kj.transpose(-2, -1) / d**0.5            # (B, Bq, Bk)
            mi0 = mi
            mi = torch.maximum(mi0, Sij.max(dim=-1).values)
            Pij = torch.exp( Sij - mi[..., None] )              # (B, Bq, Bk)
            dmi_exp = torch.exp( mi0 - mi )
            li = dmi_exp * li + torch.sum(Pij, dim=-1)          # (B, Bq)
            Oi = dmi_exp[..., None] * Oi + Pij @ Vj             # (B, Bq, d)

        # Collect the tiles:
        O.append( Oi / li[..., None] )                          # (B, Bq, d)
        L.append( mi + torch.log( li ) )                        # (B, Bq)

    # Stack the tiles to form the full values:
    O = torch.cat(O, dim=-2).to(dtype)                          # cast 'O' to input dtype
    L = torch.cat(L, dim=-1)                                    # keep 'L' in float32 for higher precision

    return O, L


#%% Autograd function:

class FlashAttention2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Q, K, V, is_causal=False, Bq=16, Bk=16):
        O, L = flash_attn_forward(Q, K, V, is_causal, Bq, Bk)
        ctx.save_for_backward(L, Q, K, V, O)
        return O

    @staticmethod
    def backward(ctx):
        raise NotImplementedError


#%% Main call:

if __name__ == '__main__':

    batch_size, d = 20, 128
    Nq, Bq, Nk, Bk = 32, 16, 32, 16                   # seq-lens
    Q = torch.randn((batch_size, Nq, d), requires_grad=True)
    K = torch.randn((batch_size, Nk, d), requires_grad=True)
    V = torch.randn((batch_size, Nk, d), requires_grad=True)

    flash_attn = FlashAttention2.apply
    O = flash_attn(Q, K, V, False, Bq, Bk)

    O_direct = torch.softmax(Q @ K.transpose(-2,-1) / d**0.5, dim=-1) @ V
    torch.testing.assert_close(O, O_direct)
