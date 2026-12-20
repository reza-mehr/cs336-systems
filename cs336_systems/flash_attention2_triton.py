'''
This file contains the Triton implementation of Flash Attention 2 algorithm.

'''
#%% Imports:

import torch
import triton
import triton.language as tl

#%% Utility functions:

@triton.jit
def flash_fwd_kernel(
    Q_ptr, K_ptr, V_ptr,
    O_ptr, L_ptr,
    stride_qb, stride_qq, stride_qd,
    stride_kb, stride_kk, stride_kd,
    stride_vb, stride_vk, stride_vd,
    stride_ob, stride_oq, stride_od,
    stride_lb, stride_lq,
    N_QUERIES, N_KEYS,
    scale,                          # 1 / d ** 0.5
    D: tl.constexpr,                # head dimension
    Q_TILE_SIZE: tl.constexpr,      # Bq
    K_TILE_SIZE: tl.constexpr,      # Bk
    is_causal: tl.constexpr,
):
    '''
    Function to implement the tiled forward pass of FlashAttention-2 using Triton.
    One program computes one query tile of one batch element: it loads Q_i once, loops over all key/value tiles with the online-softmax update (Algorithm 1), and writes O_i and L_i. Launch with grid = (cdiv(N_QUERIES, Q_TILE_SIZE), batch_size).
    Keys are not masked: N_KEYS must be a multiple of K_TILE_SIZE, otherwise the zero-padded keys of the last tile enter the softmax.

    Parameters
    ----------
    Q_ptr: pointer
        Queries, tensor of shape (batch_size, N_QUERIES, D).
    K_ptr: pointer
        Keys, tensor of shape (batch_size, N_KEYS, D).
    V_ptr: pointer
        Values, tensor of shape (batch_size, N_KEYS, D).
    O_ptr: pointer
        Output, tensor of shape (batch_size, N_QUERIES, D), same dtype as Q. Written by the kernel.
    L_ptr: pointer
        Log-sum-exp of the scaled scores per query row, fp32 tensor of shape (batch_size, N_QUERIES). Written by the kernel; saved for the backward pass.
    stride_qb, stride_qq, stride_qd: int
        Strides of Q, in elements, along the batch, query, and head dimensions.
    stride_kb, stride_kk, stride_kd: int
        Strides of K, in elements, along the batch, key, and head dimensions.
    stride_vb, stride_vk, stride_vd: int
        Strides of V, in elements, along the batch, key, and head dimensions.
    stride_ob, stride_oq, stride_od: int
        Strides of O, in elements, along the batch, query, and head dimensions.
    stride_lb, stride_lq: int
        Strides of L, in elements, along the batch and query dimensions.
    N_QUERIES: int
        Number of queries (query sequence length), N_q.
    N_KEYS: int
        Number of keys/values (key sequence length), N_k.
    scale: float
        Score scaling factor, 1 / sqrt(D).
    D: tl.constexpr
        Head dimension, d. Compile-time because it sets the tile shapes.
    Q_TILE_SIZE: tl.constexpr
        Query rows per tile, B_q (at least 16).
    K_TILE_SIZE: tl.constexpr
        Key/value rows per tile, B_k (at least 16).
    is_causal: tl.constexpr
        Apply causal mask if True.

    '''
    # Program grid indices:
    query_tile_index = tl.program_id(0)
    batch_index = tl.program_id(1)

    # Block pointers:
    Q_block_ptr = tl.make_block_ptr(
        # Start of this batch element's Q: skip batch_index whole (N_QUERIES, D) matrices:
        Q_ptr + batch_index * stride_qb,
        # Shape of one batch element's 2D matrix (batch dim already folded into the base pointer above); Triton uses it for boundary checks:
        shape=(N_QUERIES, D),
        # How far apart neighbouring elements are in memory: moving down one row skips stride_qq elements, moving right one column skips stride_qd elements. A property of the tensor's layout; the same for every program:
        strides=(stride_qq, stride_qd),
        # Where this program's tile starts, as a (row, col) index, not an address. Different for every program. Triton turns it into an address with the strides: (Q_ptr + batch_index·stride_qb) + row·stride_qq + col·stride_qd
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        # Size of the tile each tl.load reads: Q_TILE_SIZE rows, all D columns:
        block_shape=(Q_TILE_SIZE, D),
        # Dimensions from fastest-varying (stride 1) to slowest, i.e. np.argsort(strides), dim 1 (D) is contiguous in memory:
        order=(1, 0),
        )
    K_block_ptr = tl.make_block_ptr(
        K_ptr + batch_index * stride_kb,
        shape=(N_KEYS, D),
        strides=(stride_kk, stride_kd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
        )
    V_block_ptr = tl.make_block_ptr(
        V_ptr + batch_index * stride_vb,
        shape=(N_KEYS, D),
        strides=(stride_vk, stride_vd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
        )
    O_block_ptr = tl.make_block_ptr(
        O_ptr + batch_index * stride_ob,
        shape=(N_QUERIES, D),
        strides=(stride_oq, stride_od),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
        )
    L_block_ptr = tl.make_block_ptr(
        L_ptr + batch_index * stride_lb,
        shape=(N_QUERIES,),
        strides=(stride_lq,),
        offsets=(query_tile_index * Q_TILE_SIZE,),
        block_shape=(Q_TILE_SIZE,),
        order=(0,),
        )

    # Initialization:
    Qi = tl.load(Q_block_ptr, boundary_check=(0, 1), padding_option='zero')
    Oi = tl.zeros((Q_TILE_SIZE, D), dtype=tl.float32)
    li = tl.zeros((Q_TILE_SIZE,), dtype=tl.float32)
    mi = tl.full((Q_TILE_SIZE,), float('-inf'), dtype=tl.float32)

    # Exclude contributions from top right tiles to attention scores for causal attention:
    jmax = tl.cdiv(N_KEYS, K_TILE_SIZE)       # Tk
    if is_causal: jmax = tl.minimum( jmax, tl.cdiv( (query_tile_index + 1) * Q_TILE_SIZE, K_TILE_SIZE ) )

    # Loop over key/value tiles:
    for j in range(jmax):
        # Load current key/value tiles:
        Kj = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option='zero')
        Vj = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option='zero')

        # Online softmax update:
        Sij = tl.dot( Qi, tl.trans(Kj) ) * scale    # (Q_TILE_SIZE, D) @ (D, K_TILE_SIZE) -> (Q_TILE_SIZE, K_TILE_SIZE)
        if is_causal:                               # mask non-causal score contributions
            k_q_inds = j * K_TILE_SIZE - query_tile_index * Q_TILE_SIZE + \
                tl.arange(0, K_TILE_SIZE)[None, :] - tl.arange(0, Q_TILE_SIZE)[:, None]
            Sij = tl.where(k_q_inds<=0, Sij, -1e6)  # (Q_TILE_SIZE, K_TILE_SIZE)
        mi0 = mi
        mi = tl.maximum(mi0, tl.max(Sij, axis=1))   # (Q_TILE_SIZE, )
        Pij = tl.exp( Sij - mi[:, None] )           # (Q_TILE_SIZE, K_TILE_SIZE)
        dmi_exp = tl.exp( mi0 - mi )
        li = dmi_exp * li + tl.sum(Pij, axis=1)     # (Q_TILE_SIZE, )
        Oi = tl.dot( Pij.to(Vj.dtype), Vj,
                    acc = dmi_exp[:, None] * Oi)    # (Q_TILE_SIZE, K_TILE_SIZE) @ (K_TILE_SIZE, D) -> (Q_TILE_SIZE, D)

        # Move the pointers to the next tiles:
        K_block_ptr = K_block_ptr.advance((K_TILE_SIZE, 0))
        V_block_ptr = V_block_ptr.advance((K_TILE_SIZE, 0))

    # Compute attention values for the tile and corresponding log-sum-exp values:
    Oi = (Oi / li[:, None]).to(O_block_ptr.type.element_ty)
    Li = mi + tl.log( li )

    # Write attention output tile Oi and corresponding log-sum-exp values Li:
    tl.store(O_block_ptr, Oi, boundary_check=(0,))
    tl.store(L_block_ptr, Li, boundary_check=(0,))

#%% Autograd function:

class FlashAttention2Triton(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Q, K, V, is_causal=False, Bq=16, Bk=16):
        '''Function to implement the forward pass of FlashAttention-2.'''

        # Initialization:
        B, Nq, d = Q.shape
        Tq = triton.cdiv(Nq, Bq)
        Nk = K.shape[1]
        grid = (Tq, B)                  # tuple of ints, one per grid axis (up to 3)

        # Error handling:
        if Nq % Bq > 0: raise ValueError(f"'Nq' not divisible by tile size 'Bq': Nq % Bq = {Nq % Bq}")
        if Nk % Bk > 0: raise ValueError(f"'Nk' not divisible by tile size 'Bk': Nk % Bk = {Nk % Bk}")

        # Allocate the output tensors:
        O = torch.empty_like(Q)         # (B, Nq, d)
        L = torch.zeros((B, Nq), device=Q.device, dtype=torch.float32)

        # Compute the attention output (forward pass):
        flash_fwd_kernel[grid](
            Q, K, V,
            O, L,
            Q.stride(0), Q.stride(1), Q.stride(2),
            K.stride(0), K.stride(1), K.stride(2),
            V.stride(0), V.stride(1), V.stride(2),
            O.stride(0), O.stride(1), O.stride(2),
            L.stride(0), L.stride(1),
            Nq, Nk,
            scale=1/d**0.5, D=d,
            Q_TILE_SIZE=Bq, K_TILE_SIZE=Bk,
            is_causal=is_causal
        )

        # Save attributes:
        ctx.save_for_backward(L, Q, K, V, O)
        ctx.is_causal = is_causal
        ctx.Bq, ctx.Bk = Bq, Bk

        return O


    @staticmethod
    def backward(ctx, dO):
        '''Function to implement the backward pass of FlashAttention-2.'''
        raise NotImplementedError


#%% Main call:

if __name__=='__main__':
    batch_size, d = 20, 128
    Nq, Bq, Nk, Bk = 32, 16, 32, 16                   # seq-lens
    Q = torch.randn((batch_size, Nq, d), requires_grad=True)
    K = torch.randn((batch_size, Nk, d), requires_grad=True)
    V = torch.randn((batch_size, Nk, d), requires_grad=True)

    # Non-causal:
    flash_attn = FlashAttention2Triton.apply
    O = flash_attn(Q, K, V, False, Bq, Bk)
    O_direct = torch.softmax(Q @ K.transpose(-2,-1) / d**0.5, dim=-1) @ V
    torch.testing.assert_close(O, O_direct)

    # Causal:
    O = flash_attn(Q, K, V, True, Bq, Bk)
    S = Q @ K.transpose(-2,-1)
    S = torch.where(torch.arange(Nq)[:, None] >= torch.arange(Nk)[None, :], S, float('-inf'))
    O_direct = torch.softmax(S / d**0.5, dim=-1) @ V
    torch.testing.assert_close(O, O_direct)
