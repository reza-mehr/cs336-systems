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
    stride_qb, stride_qh, stride_qq, stride_qd,
    stride_kb, stride_kh, stride_kk, stride_kd,
    stride_vb, stride_vh, stride_vk, stride_vd,
    stride_ob, stride_oh, stride_oq, stride_od,
    stride_lb, stride_lh, stride_lq,
    N_QUERIES, N_KEYS,
    scale,                          # 1 / d ** 0.5
    D_HEAD: tl.constexpr,           # head dimension
    Q_TILE_SIZE: tl.constexpr,      # Bq
    K_TILE_SIZE: tl.constexpr,      # Bk
    is_causal: tl.constexpr,
):
    '''
    Function to implement the tiled forward pass of FlashAttention-2 using Triton.
    One program computes one query tile of one (batch element, head) pair: it loads Q_i once, loops over all key/value tiles with the online-softmax update (Algorithm 1), and writes O_i and L_i. Launch with grid = (cdiv(N_QUERIES, Q_TILE_SIZE), batch_size, n_heads).
    Tensors may have any strides (no contiguity required); a stride-1 head dimension gives coalesced loads.
    Keys are not masked: N_KEYS must be a multiple of K_TILE_SIZE, otherwise the zero-padded keys of the last tile enter the softmax.

    Parameters
    ----------
    Q_ptr: pointer
        Queries, tensor of shape (batch_size, n_heads, N_QUERIES, D_HEAD).
    K_ptr: pointer
        Keys, tensor of shape (batch_size, n_heads, N_KEYS, D_HEAD).
    V_ptr: pointer
        Values, tensor of shape (batch_size, n_heads, N_KEYS, D_HEAD).
    O_ptr: pointer
        Output, tensor of shape (batch_size, n_heads, N_QUERIES, D_HEAD), same dtype as Q. Written by the kernel.
    L_ptr: pointer
        Log-sum-exp of the scaled scores per query row, fp32 tensor of shape (batch_size, n_heads, N_QUERIES). Written by the kernel; saved for the backward pass.
    stride_qb, stride_qh, stride_qq, stride_qd: int
        Strides of Q, in elements, along the batch, head, query, and head-dimension axes.
    stride_kb, stride_kh, stride_kk, stride_kd: int
        Strides of K, in elements, along the batch, head, key, and head-dimension axes.
    stride_vb, stride_vh, stride_vk, stride_vd: int
        Strides of V, in elements, along the batch, head, key, and head-dimension axes.
    stride_ob, stride_oh, stride_oq, stride_od: int
        Strides of O, in elements, along the batch, head, query, and head-dimension axes.
    stride_lb, stride_lh, stride_lq: int
        Strides of L, in elements, along the batch, head, and query axes.
    N_QUERIES: int
        Number of queries (query sequence length), N_q.
    N_KEYS: int
        Number of keys/values (key sequence length), N_k.
    scale: float
        Score scaling factor, 1 / sqrt(D).
    D_HEAD: tl.constexpr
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
    head_index = tl.program_id(2)

    # Block pointers:
    Q_block_ptr = tl.make_block_ptr(
        # Start of this (batch element, head) pair's Q: skip batch_index whole (n_heads, N_QUERIES, D_HEAD) blocks, then head_index whole (N_QUERIES, D_HEAD) matrices:
        Q_ptr + batch_index * stride_qb + head_index * stride_qh,
        # Shape of one (batch element, head) pair's 2D matrix (batch and head dims already folded into the base pointer above); Triton uses it for boundary checks:
        shape=(N_QUERIES, D_HEAD),
        # How far apart neighbouring elements are in memory: moving down one row skips stride_qq elements, moving right one column skips stride_qd elements. A property of the tensor's layout; the same for every program:
        strides=(stride_qq, stride_qd),
        # Where this program's tile starts, as a (row, col) index, not an address. Different for every program. Triton turns it into an address with the strides: (Q_ptr + batch_index·stride_qb + head_index·stride_qh) + row·stride_qq + col·stride_qd
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        # Size of the tile each tl.load reads: Q_TILE_SIZE rows, all D columns:
        block_shape=(Q_TILE_SIZE, D_HEAD),
        # Dimensions from fastest-varying (stride 1) to slowest, i.e. np.argsort(strides), dim 1 (D) is contiguous in memory:
        order=(1, 0),
        )
    K_block_ptr = tl.make_block_ptr(
        K_ptr + batch_index * stride_kb + head_index * stride_kh,
        shape=(N_KEYS, D_HEAD),
        strides=(stride_kk, stride_kd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D_HEAD),
        order=(1, 0),
        )
    V_block_ptr = tl.make_block_ptr(
        V_ptr + batch_index * stride_vb + head_index * stride_vh,
        shape=(N_KEYS, D_HEAD),
        strides=(stride_vk, stride_vd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D_HEAD),
        order=(1, 0),
        )
    O_block_ptr = tl.make_block_ptr(
        O_ptr + batch_index * stride_ob + head_index * stride_oh,
        shape=(N_QUERIES, D_HEAD),
        strides=(stride_oq, stride_od),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D_HEAD),
        order=(1, 0),
        )
    L_block_ptr = tl.make_block_ptr(
        L_ptr + batch_index * stride_lb + head_index * stride_lh,
        shape=(N_QUERIES,),
        strides=(stride_lq,),
        offsets=(query_tile_index * Q_TILE_SIZE,),
        block_shape=(Q_TILE_SIZE,),
        order=(0,),
        )

    # Initialization:
    Qi = tl.load(Q_block_ptr, boundary_check=(0, 1), padding_option='zero')
    Oi = tl.zeros((Q_TILE_SIZE, D_HEAD), dtype=tl.float32)
    li = tl.zeros((Q_TILE_SIZE,), dtype=tl.float32)
    mi = tl.full((Q_TILE_SIZE,), float('-inf'), dtype=tl.float32)

    # Exclude contributions from top right tiles to attention scores for causal attention:
    jmax = tl.cdiv(N_KEYS, K_TILE_SIZE)             # Tk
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

@triton.jit
def flash_bwd_dK_dV_kernel(
    Q_ptr, dO_ptr, K_ptr, V_ptr, L_ptr, D_ptr,
    dK_ptr, dV_ptr,
    stride_qb, stride_qh, stride_qq, stride_qd,
    stride_dob, stride_doh, stride_doq, stride_dod,
    stride_kb, stride_kh, stride_kk, stride_kd,
    stride_vb, stride_vh, stride_vk, stride_vd,
    stride_lb, stride_lh, stride_lq,
    stride_db, stride_dh, stride_dq,
    stride_dkb, stride_dkh, stride_dkk, stride_dkd,
    stride_dvb, stride_dvh, stride_dvk, stride_dvd,
    N_QUERIES, N_KEYS,
    scale,                          # 1 / d ** 0.5
    D_HEAD: tl.constexpr,           # head dimension
    Q_TILE_SIZE: tl.constexpr,      # Bq
    K_TILE_SIZE: tl.constexpr,      # Bk
    is_causal: tl.constexpr,
):
    '''
    Function to implement the tiled backward pass of FlashAttention-2 to compute key/value derivatives using Triton.
    One program computes one key/value tile of one (batch element, head) pair: it loads K_j and V_j once, loops over all query tiles with Algorithm 2, and writes dK_j and dV_j. Launch with grid = (cdiv(N_KEYS, K_TILE_SIZE), batch_size, n_heads).
    Queries are not masked: N_QUERIES must be a multiple of Q_TILE_SIZE, otherwise the zero-padded queries of the last tile enter the computations.

    Parameters
    ----------
    Q_ptr: pointer
        Queries, tensor of shape (batch_size, n_heads, N_QUERIES, D_HEAD).
    dO_ptr: pointer
        Attention layer output derivative, tensor of shape (batch_size, n_heads, N_QUERIES, D_HEAD).
    K_ptr: pointer
        Keys, tensor of shape (batch_size, n_heads, N_KEYS, D_HEAD).
    V_ptr: pointer
        Values, tensor of shape (batch_size, n_heads, N_KEYS, D_HEAD).
    L_ptr: pointer
        Log-sum-exp of the scaled scores per query row, fp32 tensor of shape (batch_size, n_heads, N_QUERIES).
    D_ptr: pointer
        Rowsum(O * dO) computed outside triton grids per query row, fp32 tensor of shape (batch_size, n_heads, N_QUERIES).
    dK_ptr: pointer
        Key derivatives, tensor of shape (batch_size, n_heads, N_KEYS, D_HEAD). Written by the kernel.
    dV_ptr: pointer
        Value derivatives, tensor of shape (batch_size, n_heads, N_KEYS, D_HEAD). Written by the kernel.
    stride_qb, stride_qh, stride_qq, stride_qd: int
        Strides of Q, in elements, along the batch, head, query, and head-dimension axes.
    stride_dob, stride_doh, stride_doq, stride_dod: int
        Strides of dO, in elements, along the batch, head, query, and head-dimension axes.
    stride_kb, stride_kh, stride_kk, stride_kd: int
        Strides of K, in elements, along the batch, head, key, and head-dimension axes.
    stride_vb, stride_vh, stride_vk, stride_vd: int
        Strides of V, in elements, along the batch, head, key, and head-dimension axes.
    stride_lb, stride_lh, stride_lq: int
        Strides of L, in elements, along the batch, head, and query axes.
    stride_db, stride_dh, stride_dq: int
        Strides of D, in elements, along the batch, head, and query axes.
    stride_dkb, stride_dkh, stride_dkk, stride_dkd: int
        Strides of dK, in elements, along the batch, head, key, and head-dimension axes.
    stride_dvb, stride_dvh, stride_dvk, stride_dvd: int
        Strides of dV, in elements, along the batch, head, key, and head-dimension axes.
    N_QUERIES: int
        Number of queries (query sequence length), N_q.
    N_KEYS: int
        Number of keys/values (key sequence length), N_k.
    scale: float
        Score scaling factor, 1 / sqrt(D).
    D_HEAD: tl.constexpr
        Head dimension, d. Compile-time because it sets the tile shapes.
    Q_TILE_SIZE: tl.constexpr
        Query rows per tile, B_q (at least 16).
    K_TILE_SIZE: tl.constexpr
        Key/value rows per tile, B_k (at least 16).
    is_causal: tl.constexpr
        Apply causal mask if True.

    '''
    # Program grid indices:
    key_tile_index = tl.program_id(0)
    batch_index = tl.program_id(1)
    head_index = tl.program_id(2)

    # Exclude contributions from top query tiles for causal attention (query tile index lower-bounded):
    imin = key_tile_index * K_TILE_SIZE // Q_TILE_SIZE if is_causal else 0

    # Block pointers (see flash_fwd_kernel() for detailed documentation of arguments):
    Q_block_ptr = tl.make_block_ptr(
        Q_ptr + batch_index * stride_qb + head_index * stride_qh,
        shape=(N_QUERIES, D_HEAD),
        strides=(stride_qq, stride_qd),
        offsets=(imin * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D_HEAD),
        order=(1, 0),
        )
    dO_block_ptr = tl.make_block_ptr(
        dO_ptr + batch_index * stride_dob + head_index * stride_doh,
        shape=(N_QUERIES, D_HEAD),
        strides=(stride_doq, stride_dod),
        offsets=(imin * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D_HEAD),
        order=(1, 0),
        )
    K_block_ptr = tl.make_block_ptr(
        K_ptr + batch_index * stride_kb + head_index * stride_kh,
        shape=(N_KEYS, D_HEAD),
        strides=(stride_kk, stride_kd),
        offsets=(key_tile_index * K_TILE_SIZE, 0),
        block_shape=(K_TILE_SIZE, D_HEAD),
        order=(1, 0),
        )
    V_block_ptr = tl.make_block_ptr(
        V_ptr + batch_index * stride_vb + head_index * stride_vh,
        shape=(N_KEYS, D_HEAD),
        strides=(stride_vk, stride_vd),
        offsets=(key_tile_index * K_TILE_SIZE, 0),
        block_shape=(K_TILE_SIZE, D_HEAD),
        order=(1, 0),
        )
    L_block_ptr = tl.make_block_ptr(
        L_ptr + batch_index * stride_lb + head_index * stride_lh,
        shape=(N_QUERIES,),
        strides=(stride_lq,),
        offsets=(imin * Q_TILE_SIZE,),
        block_shape=(Q_TILE_SIZE,),
        order=(0,),
        )
    D_block_ptr = tl.make_block_ptr(
        D_ptr + batch_index * stride_db + head_index * stride_dh,
        shape=(N_QUERIES,),
        strides=(stride_dq,),
        offsets=(imin * Q_TILE_SIZE,),
        block_shape=(Q_TILE_SIZE,),
        order=(0,),
        )
    dK_block_ptr = tl.make_block_ptr(
        dK_ptr + batch_index * stride_dkb + head_index * stride_dkh,
        shape=(N_KEYS, D_HEAD),
        strides=(stride_dkk, stride_dkd),
        offsets=(key_tile_index * K_TILE_SIZE, 0),
        block_shape=(K_TILE_SIZE, D_HEAD),
        order=(1, 0),
        )
    dV_block_ptr = tl.make_block_ptr(
        dV_ptr + batch_index * stride_dvb + head_index * stride_dvh,
        shape=(N_KEYS, D_HEAD),
        strides=(stride_dvk, stride_dvd),
        offsets=(key_tile_index * K_TILE_SIZE, 0),
        block_shape=(K_TILE_SIZE, D_HEAD),
        order=(1, 0),
        )

    # Initialization:
    Kj = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option='zero')         # (K_TILE_SIZE, D)
    Vj = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option='zero')         # (K_TILE_SIZE, D)
    dKj = tl.zeros((K_TILE_SIZE, D_HEAD), dtype=tl.float32)
    dVj = tl.zeros((K_TILE_SIZE, D_HEAD), dtype=tl.float32)
    imax = tl.cdiv(N_QUERIES, Q_TILE_SIZE)          # Tq

    # Loop over query tiles:
    for i in range(imin, imax):
        # Load current tiles:
        Qi = tl.load(Q_block_ptr, boundary_check=(0, 1), padding_option='zero')     # (Q_TILE_SIZE, D)
        dOi = tl.load(dO_block_ptr, boundary_check=(0, 1), padding_option='zero')   # (Q_TILE_SIZE, D)
        Li = tl.load(L_block_ptr, boundary_check=(0,), padding_option='zero')       # (Q_TILE_SIZE,)
        Di = tl.load(D_block_ptr, boundary_check=(0,), padding_option='zero')       # (Q_TILE_SIZE,)

        # Key/value derivative update:
        Sij = tl.dot( Qi, tl.trans(Kj) ) * scale    # (Q_TILE_SIZE, D) @ (D, K_TILE_SIZE) -> (Q_TILE_SIZE, K_TILE_SIZE)
        if is_causal:                               # mask non-causal score contributions
            k_q_inds = key_tile_index * K_TILE_SIZE - i * Q_TILE_SIZE + \
                tl.arange(0, K_TILE_SIZE)[None, :] - tl.arange(0, Q_TILE_SIZE)[:, None]
            Sij = tl.where(k_q_inds<=0, Sij, -1e6)  # (Q_TILE_SIZE, K_TILE_SIZE)
        Pij = tl.exp( Sij - Li[:, None] )           # (Q_TILE_SIZE, K_TILE_SIZE)
        dVj = tl.dot(tl.trans(Pij).to(dOi.dtype),
                     dOi, acc=dVj)                  # (K_TILE_SIZE, Q_TILE_SIZE) @ (Q_TILE_SIZE, D) -> (K_TILE_SIZE, D)
        dPij = tl.dot(dOi, tl.trans(Vj))            # (Q_TILE_SIZE, D) @ (D, K_TILE_SIZE) -> (Q_TILE_SIZE, K_TILE_SIZE)
        dSij = Pij * (dPij - Di[:, None])           # (Q_TILE_SIZE, K_TILE_SIZE)
        dKj = tl.dot(tl.trans(dSij).to(Qi.dtype), Qi,
                     acc = dKj)                     # (K_TILE_SIZE, Q_TILE_SIZE) @ (Q_TILE_SIZE, D) -> (K_TILE_SIZE, D)

        # Move the pointers to the next tiles:
        Q_block_ptr = Q_block_ptr.advance((Q_TILE_SIZE, 0))
        dO_block_ptr = dO_block_ptr.advance((Q_TILE_SIZE, 0))
        L_block_ptr = L_block_ptr.advance((Q_TILE_SIZE,))
        D_block_ptr = D_block_ptr.advance((Q_TILE_SIZE,))

    # Scale the derivative once at the end (so tl.dot(..., acc=dKj) optimization could be used):
    dKj = dKj * scale

    # Write key and value derivative tiles:
    tl.store(dK_block_ptr, dKj.to(K_block_ptr.type.element_ty), boundary_check=(0,))
    tl.store(dV_block_ptr, dVj.to(V_block_ptr.type.element_ty), boundary_check=(0,))

@triton.jit
def flash_bwd_dQ_kernel(
    Q_ptr, dO_ptr, K_ptr, V_ptr, L_ptr, D_ptr,
    dQ_ptr,
    stride_qb, stride_qh, stride_qq, stride_qd,
    stride_dob, stride_doh, stride_doq, stride_dod,
    stride_kb, stride_kh, stride_kk, stride_kd,
    stride_vb, stride_vh, stride_vk, stride_vd,
    stride_lb, stride_lh, stride_lq,
    stride_db, stride_dh, stride_dq,
    stride_dqb, stride_dqh, stride_dqq, stride_dqd,
    N_QUERIES, N_KEYS,
    scale,                          # 1 / d ** 0.5
    D_HEAD: tl.constexpr,           # head dimension
    Q_TILE_SIZE: tl.constexpr,      # Bq
    K_TILE_SIZE: tl.constexpr,      # Bk
    is_causal: tl.constexpr,
):
    '''
    Function to implement the tiled backward pass of FlashAttention-2 to compute query derivatives using Triton.
    One program computes one query tile of one (batch element, head) pair: it loads Q_i, dO_i, L_i, and D_i once, loops over all key/value tiles with Algorithm 2, and writes dQ_i. Launch with grid = (cdiv(N_QUERIES, Q_TILE_SIZE), batch_size, n_heads).
    Key/values are not masked: N_KEYS must be a multiple of K_TILE_SIZE, otherwise the zero-padded key/values of the last tile enter the computations.

    Parameters
    ----------
    Q_ptr: pointer
        Queries, tensor of shape (batch_size, n_heads, N_QUERIES, D_HEAD).
    dO_ptr: pointer
        Attention layer output derivative, tensor of shape (batch_size, n_heads, N_QUERIES, D_HEAD).
    K_ptr: pointer
        Keys, tensor of shape (batch_size, n_heads, N_KEYS, D_HEAD).
    V_ptr: pointer
        Values, tensor of shape (batch_size, n_heads, N_KEYS, D_HEAD).
    L_ptr: pointer
        Log-sum-exp of the scaled scores per query row, fp32 tensor of shape (batch_size, n_heads, N_QUERIES).
    D_ptr: pointer
        Rowsum(O * dO) computed outside triton grids per query row, fp32 tensor of shape (batch_size, n_heads, N_QUERIES).
    dQ_ptr: pointer
        Query derivatives, tensor of shape (batch_size, n_heads, N_QUERIES, D_HEAD). Written by the kernel.
    stride_qb, stride_qh, stride_qq, stride_qd: int
        Strides of Q, in elements, along the batch, head, query, and head-dimension axes.
    stride_dob, stride_doh, stride_doq, stride_dod: int
        Strides of dO, in elements, along the batch, head, query, and head-dimension axes.
    stride_kb, stride_kh, stride_kk, stride_kd: int
        Strides of K, in elements, along the batch, head, key, and head-dimension axes.
    stride_vb, stride_vh, stride_vk, stride_vd: int
        Strides of V, in elements, along the batch, head, key, and head-dimension axes.
    stride_lb, stride_lh, stride_lq: int
        Strides of L, in elements, along the batch, head, and query axes.
    stride_db, stride_dh, stride_dq: int
        Strides of D, in elements, along the batch, head, and query axes.
    stride_dqb, stride_dqh, stride_dqq, stride_dqd: int
        Strides of dQ, in elements, along the batch, head, query, and head-dimension axes.
    N_QUERIES: int
        Number of queries (query sequence length), N_q.
    N_KEYS: int
        Number of keys/values (key sequence length), N_k.
    scale: float
        Score scaling factor, 1 / sqrt(D).
    D_HEAD: tl.constexpr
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
    head_index = tl.program_id(2)

    # Block pointers (see flash_fwd_kernel() for detailed documentation of arguments):
    Q_block_ptr = tl.make_block_ptr(
        Q_ptr + batch_index * stride_qb + head_index * stride_qh,
        shape=(N_QUERIES, D_HEAD),
        strides=(stride_qq, stride_qd),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D_HEAD),
        order=(1, 0),
        )
    dO_block_ptr = tl.make_block_ptr(
        dO_ptr + batch_index * stride_dob + head_index * stride_doh,
        shape=(N_QUERIES, D_HEAD),
        strides=(stride_doq, stride_dod),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D_HEAD),
        order=(1, 0),
        )
    K_block_ptr = tl.make_block_ptr(
        K_ptr + batch_index * stride_kb + head_index * stride_kh,
        shape=(N_KEYS, D_HEAD),
        strides=(stride_kk, stride_kd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D_HEAD),
        order=(1, 0),
        )
    V_block_ptr = tl.make_block_ptr(
        V_ptr + batch_index * stride_vb + head_index * stride_vh,
        shape=(N_KEYS, D_HEAD),
        strides=(stride_vk, stride_vd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D_HEAD),
        order=(1, 0),
        )
    L_block_ptr = tl.make_block_ptr(
        L_ptr + batch_index * stride_lb + head_index * stride_lh,
        shape=(N_QUERIES,),
        strides=(stride_lq,),
        offsets=(query_tile_index * Q_TILE_SIZE,),
        block_shape=(Q_TILE_SIZE,),
        order=(0,),
        )
    D_block_ptr = tl.make_block_ptr(
        D_ptr + batch_index * stride_db + head_index * stride_dh,
        shape=(N_QUERIES,),
        strides=(stride_dq,),
        offsets=(query_tile_index * Q_TILE_SIZE,),
        block_shape=(Q_TILE_SIZE,),
        order=(0,),
        )
    dQ_block_ptr = tl.make_block_ptr(
        dQ_ptr + batch_index * stride_dqb + head_index * stride_dqh,
        shape=(N_QUERIES, D_HEAD),
        strides=(stride_dqq, stride_dqd),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D_HEAD),
        order=(1, 0),
        )

    # Initialization:
    Qi = tl.load(Q_block_ptr, boundary_check=(0, 1), padding_option='zero')         # (Q_TILE_SIZE, D)
    dOi = tl.load(dO_block_ptr, boundary_check=(0, 1), padding_option='zero')       # (Q_TILE_SIZE, D)
    Li = tl.load(L_block_ptr, boundary_check=(0,), padding_option='zero')           # (Q_TILE_SIZE,)
    Di = tl.load(D_block_ptr, boundary_check=(0,), padding_option='zero')           # (Q_TILE_SIZE,)
    dQi = tl.zeros((Q_TILE_SIZE, D_HEAD), dtype=tl.float32)

    # Exclude contributions from top right tiles to attention scores for causal attention:
    jmax = tl.cdiv(N_KEYS, K_TILE_SIZE)             # Tk
    if is_causal: jmax = tl.minimum( jmax, tl.cdiv( (query_tile_index + 1) * Q_TILE_SIZE, K_TILE_SIZE ) )

    # Loop over key/value tiles:
    for j in range(jmax):
        # Load current tiles:
        Kj = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option='zero')     # (K_TILE_SIZE, D)
        Vj = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option='zero')     # (K_TILE_SIZE, D)

        # Query derivative update:
        Sij = tl.dot( Qi, tl.trans(Kj) ) * scale    # (Q_TILE_SIZE, D) @ (D, K_TILE_SIZE) -> (Q_TILE_SIZE, K_TILE_SIZE)
        if is_causal:                               # mask non-causal score contributions
            k_q_inds = j * K_TILE_SIZE - query_tile_index * Q_TILE_SIZE + \
                tl.arange(0, K_TILE_SIZE)[None, :] - tl.arange(0, Q_TILE_SIZE)[:, None]
            Sij = tl.where(k_q_inds<=0, Sij, -1e6)  # (Q_TILE_SIZE, K_TILE_SIZE)
        Pij = tl.exp( Sij - Li[:, None] )           # (Q_TILE_SIZE, K_TILE_SIZE)
        dPij = tl.dot(dOi, tl.trans(Vj))            # (Q_TILE_SIZE, D) @ (D, K_TILE_SIZE) -> (Q_TILE_SIZE, K_TILE_SIZE)
        dSij = Pij * (dPij - Di[:, None])           # (Q_TILE_SIZE, K_TILE_SIZE)
        dQi = tl.dot(dSij.to(Kj.dtype), Kj,
                     acc = dQi)                     # (Q_TILE_SIZE, K_TILE_SIZE) @ (K_TILE_SIZE, D) -> (Q_TILE_SIZE, D)

        # Move the pointers to the next tiles:
        K_block_ptr = K_block_ptr.advance((K_TILE_SIZE, 0))
        V_block_ptr = V_block_ptr.advance((K_TILE_SIZE, 0))

    # Scale the derivative once at the end (so tl.dot(..., acc=dQi) optimization could be used):
    dQi = dQi * scale

    # Write query derivative tiles:
    tl.store(dQ_block_ptr, dQi.to(Q_block_ptr.type.element_ty), boundary_check=(0,))

#%% Autograd function:

class FlashAttention2Triton(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Q, K, V, is_causal=False, Bq=16, Bk=16):
        '''Function to implement the forward pass of FlashAttention-2.'''

        # Initialization:
        shq = Q.shape
        no_head_dim = len(shq) == 3     # no head dimension
        if len(shq) == 4:
            Nb, Nh, Nq, d = shq
        elif len(shq) == 3:
            Nh = 1                      # number of heads
            Nb, Nq, d = shq             # number of batches, query length, attention dimension
            Q, K, V = Q.unsqueeze(1), K.unsqueeze(1), V.unsqueeze(1)
        else:
            raise ValueError(f"Unsupported query tensor dimensions: {shq}")
        Nk = K.shape[-2]
        Tq = triton.cdiv(Nq, Bq)
        grid = (Tq, Nb, Nh)             # Triton grid of thread blocks, tuple of ints, one per grid axis (up to 3)

        # Error handling:
        if not K.dim() == Q.dim():
            raise ValueError(F"Keys have inconsistent dimensions with queries: {K.dim()} vs {Q.dim()}")
        if not V.dim() == Q.dim():
            raise ValueError(F"Values have inconsistent dimensions with queries: {V.dim()} vs {Q.dim()}")
        if Nq % Bq > 0: raise ValueError(f"'Nq' not divisible by tile size 'Bq': Nq % Bq = {Nq % Bq}")
        if Nk % Bk > 0: raise ValueError(f"'Nk' not divisible by tile size 'Bk': Nk % Bk = {Nk % Bk}")

        # Allocate the output tensors:
        O = torch.empty_like(Q)         # (Nb, Nh, Nq, d)
        L = torch.zeros((Nb, Nh, Nq), device=Q.device, dtype=torch.float32)

        # Compute the attention output (forward pass):
        flash_fwd_kernel[grid](
            Q, K, V,
            O, L,
            *Q.stride(), *K.stride(), *V.stride(),
            *O.stride(), *L.stride(),
            Nq, Nk,
            scale=1/d**0.5, D_HEAD=d,
            Q_TILE_SIZE=Bq, K_TILE_SIZE=Bk,
            is_causal=is_causal
        )
        if no_head_dim: L = L.view([Nb, Nq])        # not necessary, added to pass the course test

        # Save attributes:
        ctx.save_for_backward(L, Q, K, V, O)
        ctx.no_head_dim, ctx.is_causal = no_head_dim, is_causal
        ctx.Bq, ctx.Bk = Bq, Bk

        # Convert back to input shape if no attention heads:
        if no_head_dim: O = O.view([Nb, Nq, d])

        return O


    @staticmethod
    def backward(ctx, dO):
        '''Function to implement the backward pass of FlashAttention-2.'''

        # Attributes:
        L, Q, K, V, O = ctx.saved_tensors
        no_head_dim, is_causal = ctx.no_head_dim, ctx.is_causal
        Bq, Bk = ctx.Bq, ctx.Bk

        # Initialization:
        Nb, Nh, Nq, d = Q.shape
        if no_head_dim:
            dO = dO.unsqueeze(1)
            L = L.unsqueeze(1)
        Nk = K.shape[-2]
        Tq, Tk = triton.cdiv(Nq, Bq), triton.cdiv(Nk, Bk)
        grid_q = (Tq, Nb, Nh)           # Triton grid of thread blocks, tuple of ints, one per grid axis (up to 3)
        grid_k = (Tk, Nb, Nh)           # Triton grid of thread blocks, tuple of ints, one per grid axis (up to 3)

        # Allocate the derivative tensors:
        dQ = torch.empty_like(Q)        # (Nb, Nh, Nq, d)
        dK = torch.empty_like(K)        # (Nb, Nh, Nk, d)
        dV = torch.empty_like(V)        # (Nb, Nh, Nk, d)

        # Compute rowsum(P * dP) = rowsum(O * dO) outside triton grids:
        D_rowsum = torch.sum(O * dO.to(torch.float32), dim=-1)  # sum((Nb, Nh, Nq, d) * (..., d), dim=-1) -> (Nb, Nh, Nq)

        # Compute the key/value derivatives:
        flash_bwd_dK_dV_kernel[grid_k](
            Q, dO, K, V, L, D_rowsum,
            dK, dV,
            *Q.stride(), *dO.stride(), *K.stride(), *V.stride(), *L.stride(), *D_rowsum.stride(),
            *dK.stride(), *dV.stride(),
            Nq, Nk,
            scale=1/d**0.5, D_HEAD=d,
            Q_TILE_SIZE=Bq, K_TILE_SIZE=Bk,
            is_causal=is_causal
        )

        # Compute the query derivatives:
        flash_bwd_dQ_kernel[grid_q](
            Q, dO, K, V, L, D_rowsum,
            dQ,
            *Q.stride(), *dO.stride(), *K.stride(), *V.stride(), *L.stride(), *D_rowsum.stride(),
            *dQ.stride(),
            Nq, Nk,
            scale=1/d**0.5, D_HEAD=d,
            Q_TILE_SIZE=Bq, K_TILE_SIZE=Bk,
            is_causal=is_causal
        )

        # Convert back to input shape if no attention heads:
        if no_head_dim:
            dQ = dQ.view([Nb, Nq, d])
            dK, dV = dK.view([Nb, Nk, d]), dV.view([Nb, Nk, d])

        return dQ, dK, dV, *[None]*3        # return None for non-tensor inputs in forward

#%% Main utilities:

def _test_attention_implementations(Nb, Nq, Nk, d, Nh=None, Bq=16, Bk=16, is_causal=False):
    '''Function to construct random tensors and test the Triton implementation of FlashAttention2 against PyTorch and manual implementations.'''

    print(f"Testing FlashAttention2 for Nh={Nh} and is_causal={is_causal} ...")

    # Initialization:
    shq = (Nb, Nq, d) if Nh is None else (Nb, Nh, Nq, d)
    shk = (Nb, Nk, d) if Nh is None else (Nb, Nh, Nk, d)
    Q = torch.randn(shq, requires_grad=True)
    K = torch.randn(shk, requires_grad=True)
    V = torch.randn(shk, requires_grad=True)
    dO = torch.randn(shq)

    # Triton forward and backward passes:
    flash_attn = FlashAttention2Triton.apply
    O = flash_attn(Q, K, V, is_causal, Bq, Bk)
    dQ, dK, dV = torch.autograd.grad(O, (Q, K, V), grad_outputs=dO)

    # PyTorch forward and backward passes:
    if Nh is None and not is_causal:
        from cs336_systems.flash_attention2_pytorch import FlashAttention2Torch
        flash_attn_torch = FlashAttention2Torch.apply
        O_torch = flash_attn_torch(Q, K, V, is_causal, Bq, Bk)
        dQ_torch, dK_torch, dV_torch = torch.autograd.grad(O_torch, (Q, K, V), grad_outputs=dO)
        torch.testing.assert_close(O, O_torch)
        torch.testing.assert_close(dQ, dQ_torch)
        torch.testing.assert_close(dK, dK_torch)
        torch.testing.assert_close(dV, dV_torch)

    # Manual forward and backward passes:
    if not is_causal:
        O_direct = torch.softmax(Q @ K.transpose(-2,-1) / d**0.5, dim=-1) @ V
    else:
        S = Q @ K.transpose(-2,-1)
        S = torch.where(torch.arange(Nq)[:, None] >= torch.arange(Nk)[None, :], S, float('-inf'))
        O_direct = torch.softmax(S / d**0.5, dim=-1) @ V
    dQ_direct, dK_direct, dV_direct = torch.autograd.grad(O_direct, (Q, K, V), grad_outputs=dO)
    torch.testing.assert_close(O, O_direct)
    torch.testing.assert_close(dQ, dQ_direct)
    torch.testing.assert_close(dK, dK_direct)
    torch.testing.assert_close(dV, dV_direct)


#%% Main call:

if __name__=='__main__':

    # Initialization:
    Nb, d = 20, 128
    Nq, Bq, Nk, Bk = 32, 16, 32, 16                   # seq-lens

    # Cross reference forward and backward passes of FlashAttention2 with manual and torch implementations:
    for Nh in [None, 10]:
        for is_causal in [False, True]:
            _test_attention_implementations(Nb, Nq, Nk, d, Nh, Bq, Bk, is_causal)
