'''
This file contains the PyTorch implementation of Flash Attention 2 algorithm.

'''
#%% Imports:

import torch

#%% Utility functions:

def flash_attn_forward(Q, K, V, is_causal, Bq, Bk):
    '''
    Function to compute the forward pass of FlashAttention-2 using tiling.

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
        Attention with the same precision as input tensors.
    L (B, Nq): tensor
        Log-sum-exp values for softmax rows with float32 precision.

    Raises
    ------
    ValueError
        If Nq or Nk are not divisible by Bq or Bk, respectively.
    NotImplementedError
        If causal attention is requested.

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
    O = torch.cat(O, dim=-2).to(dtype)                          # (B, Nq, d) - cast 'O' to input dtype
    L = torch.cat(L, dim=-1)                                    # (B, Nq) - float32 for higher precision

    return O, L


def flash_attn_backward(Q, O, dO, K, V, L):
    '''
    Function to implement the backward pass of FlashAttention-2.
    Unlike tiled implementation in flash_attn_backward_tiled(), this version materializes the (B, Nq, Nk) tensors S, P, dP, dS.

    Parameters
    ----------
    Q (B, Nq, d): tensor
        Query.
    O (B, Nq, d): tensor
        Attention with the same precision as input tensors.
    dO (B, Nq, d): tensor
        Upstream derivative for attention tensor 'O'.
    K (B, Nk, d): tensor
        Key.
    V (B, Nk, d): tensor
        Value.
    L (B, Nq): tensor
        Log-sum-exp values for softmax rows with float32 precision.

    Returns
    -------
    dQ (B, Nq, d): tensor
        Query derivative with the same precision as input tensors.
    dK (B, Nk, d): tensor
        Key derivative with the same precision as input tensors.
    dV (B, Nk, d): tensor
        Value derivative with the same precision as input tensors.

    '''
    # Initialization:
    dtype = Q.dtype
    d = Q.shape[-1]
    Q, O, dO = Q.to(torch.float32), O.to(torch.float32), dO.to(torch.float32)
    K, V, L = K.to(torch.float32), V.to(torch.float32), L.to(torch.float32)

    D = torch.sum(O * dO, dim=-1)                   # sum((B, Nq, d) * (B, Nq, d), dim=-1) -> (B, Nq)

    # Equations 13-19:
    S = Q @ K.transpose(-2, -1) / d**0.5            # (B, Nq, d) @ (B, d, Nk) -> (B, Nq, Nk)
    P = torch.exp(S - L[..., None])                 # (B, Nq, Nk) - (B, Nq, .) -> (B, Nq, Nk)
    dV = P.transpose(-2, -1) @ dO                   # (B, Nk, Nq) @ (B, Nq, d) -> (B, Nk, d)
    dP = dO @ V.transpose(-2, -1)                   # (B, Nq, d) @ (B, d, Nk) -> (B, Nq, Nk)
    dS = P * (dP - D[..., None])                    # (B, Nq, Nk) - (B, Nq, .) -> (B, Nq, Nk)
    dQ = dS @ K / d**0.5                            # (B, Nq, Nk) @ (B, Nk, d) -> (B, Nq, d)
    dK = dS.transpose(-2, -1) @ Q / d**0.5          # (B, Nk, Nq) @ (B, Nq, d) -> (B, Nk, d)

    # Cast the derivatives back to the input data type:
    dQ, dK, dV = dQ.to(dtype), dK.to(dtype), dV.to(dtype)

    return dQ, dK, dV

# Compile the backward function at module level:
flash_attn_backward_compiled = torch.compile(flash_attn_backward)


def flash_attn_backward_tiled(Q, O, dO, K, V, L, Bq, Bk):
    '''
    Function to implement the backward pass of FlashAttention-2 using tiling.

    Parameters
    ----------
    Q (B, Nq, d): tensor
        Query.
    O (B, Nq, d): tensor
        Attention with the same precision as input tensors.
    dO (B, Nq, d): tensor
        Upstream derivative for attention tensor 'O'.
    K (B, Nk, d): tensor
        Key.
    V (B, Nk, d): tensor
        Value.
    L (B, Nq): tensor
        Log-sum-exp values for softmax rows with float32 precision.
    Bq: int
        Number of rows in query tiles.
    Bk: int
        Number of rows in key and value tiles.

    Returns
    -------
    dQ (B, Nq, d): tensor
        Query derivative with the same precision as input tensors.
    dK (B, Nk, d): tensor
        Key derivative with the same precision as input tensors.
    dV (B, Nk, d): tensor
        Value derivative with the same precision as input tensors.

    '''
    # Initialization:
    device, dtype = Q.device, Q.dtype
    B, Nq, d = Q.shape
    Nk = K.shape[-2]
    dQ, dK, dV = [], [], []

    # Number of tiles:
    Tq, Tk = Nq // Bq, Nk // Bk

    D = torch.sum(O * dO.to(torch.float32), dim=-1)             # sum((B, Nq, d) * (B, Nq, d), dim=-1) -> (B, Nq)

    # Loop over row tiles of key and value matrices:
    for j in range(Tk):
        Kj = K[..., j*Bk:(j+1)*Bk, :].to(torch.float32)         # (B, Bk, d)
        Vj = V[..., j*Bk:(j+1)*Bk, :].to(torch.float32)         # (B, Bk, d)
        dKj = torch.zeros((B, Bk, d), device=device)
        dVj = torch.zeros((B, Bk, d), device=device)

        # Loop over row tiles of query matrix:
        for i in range(Tq):
            Qi = Q[..., i*Bq:(i+1)*Bq, :].to(torch.float32)     # (B, Bq, d)
            dOi = dO[..., i*Bq:(i+1)*Bq, :].to(torch.float32)   # (B, Bq, d)
            Li = L[..., i*Bq:(i+1)*Bq]                          # (B, Bq)
            Di = D[..., i*Bq:(i+1)*Bq]                          # (B, Bq)
            Sij = Qi @ Kj.transpose(-2, -1) / d**0.5            # (B, Bq, Bk)
            Pij = torch.exp( Sij - Li[..., None] )              # (B, Bq, Bk)
            dVj = dVj + Pij.transpose(-2, -1) @ dOi             # (B, Bk, Bq) @ (B, Bq, d) -> (B, Bk, d)
            dPij = dOi @ Vj.transpose(-2, -1)                   # (B, Bq, d) @ (B, d, Bk) -> (B, Bq, Bk)
            dSij = Pij * (dPij - Di[..., None])                 # (B, Bq, Bk)
            dKj = dKj + dSij.transpose(-2, -1) @ Qi / d**0.5    # (B, Bk, Bq) @ (B, Bq, d) -> (B, Bk, d)
        dK.append(dKj); dV.append(dVj)                          # Tk * (B, Bk, d)
    dK = torch.cat(dK, dim=-2).to(dtype)                        # (B, Nk, d)
    dV = torch.cat(dV, dim=-2).to(dtype)                        # (B, Nk, d)

    # Loop over row tiles of query matrix:
    for i in range(Tq):
        Qi = Q[..., i*Bq:(i+1)*Bq, :].to(torch.float32)         # (B, Bq, d)
        dOi = dO[..., i*Bq:(i+1)*Bq, :].to(torch.float32)       # (B, Bq, d)
        Li = L[..., i*Bq:(i+1)*Bq]                              # (B, Bq)
        Di = D[..., i*Bq:(i+1)*Bq]                              # (B, Bq)
        dQi = torch.zeros((B, Bq, d), device=device)

        # Loop over row tiles of key and value matrices:
        for j in range(Tk):
            Kj = K[..., j*Bk:(j+1)*Bk, :].to(torch.float32)     # (B, Bk, d)
            Vj = V[..., j*Bk:(j+1)*Bk, :].to(torch.float32)     # (B, Bk, d)
            Sij = Qi @ Kj.transpose(-2, -1) / d**0.5            # (B, Bq, Bk)
            Pij = torch.exp( Sij - Li[..., None] )              # (B, Bq, Bk)
            dPij = dOi @ Vj.transpose(-2, -1)                   # (B, Bq, d) @ (B, d, Bk) -> (B, Bq, Bk)
            dSij = Pij * (dPij - Di[..., None])                 # (B, Bq, Bk)
            dQi = dQi + dSij @ Kj / d**0.5                      # (B, Bq, Bk) @ (B, Bk, d) -> (B, Bq, d)
        dQ.append(dQi)                                          # Tq * (B, Bq, d)
    dQ = torch.cat(dQ, dim=-2).to(dtype)                        # (B, Nq, d)

    return dQ, dK, dV

#%% Autograd function:

class FlashAttention2Torch(torch.autograd.Function):
    '''Class to implement autograd function for FlashAttention2.'''

    tiled_backward = False              # call flash_attn_backward_tiled() if True

    @staticmethod
    def forward(ctx, Q, K, V, is_causal=False, Bq=16, Bk=16):
        O, L = flash_attn_forward(Q, K, V, is_causal, Bq, Bk)
        ctx.save_for_backward(L, Q, K, V, O)
        ctx.is_causal = is_causal
        ctx.Bq, ctx.Bk = Bq, Bk
        return O

    @staticmethod
    def backward(ctx, dO):
        # Attributes:
        L, Q, K, V, O = ctx.saved_tensors
        is_causal = ctx.is_causal

        # Error handling:
        if is_causal: raise NotImplementedError("Causal backward unavailable!")

        # Backward pass:
        if FlashAttention2Torch.tiled_backward:
            Bq, Bk = ctx.Bq, ctx.Bk
            dQ, dK, dV = flash_attn_backward_tiled(Q, O, dO, K, V, L, Bq, Bk)
        else:
            dQ, dK, dV = flash_attn_backward_compiled(Q, O, dO, K, V, L)

        return dQ, dK, dV, *[None]*3        # return None for non-tensor inputs in forward

#%% Main call:

if __name__ == '__main__':

    batch_size, d = 20, 128
    Nq, Bq, Nk, Bk = 32, 16, 32, 16                   # seq-lens
    Q = torch.randn((batch_size, Nq, d), requires_grad=True)
    K = torch.randn((batch_size, Nk, d), requires_grad=True)
    V = torch.randn((batch_size, Nk, d), requires_grad=True)

    flash_attn = FlashAttention2Torch.apply
    O = flash_attn(Q, K, V, False, Bq, Bk)

    O_direct = torch.softmax(Q @ K.transpose(-2,-1) / d**0.5, dim=-1) @ V
    torch.testing.assert_close(O, O_direct)
