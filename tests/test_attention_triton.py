'''
Tests for the Triton implementation of FlashAttention-2 that complement the official tests in test_attention.py:
- The course test helpers on CPU under the Triton interpreter (the official Triton tests require CUDA),
- 4D (batch, heads, seq, d) and non-contiguous inputs, on CUDA, or on CPU with Triton interpreter.
- Unequal query and key tile sizes (Bq != Bk), and an autotuning smoke test.

'''
#%% Imports:

import os
import pytest
import torch
import triton

import cs336_systems.flash_attention2_triton as _fa2_triton
from .adapters import get_flashattention_autograd_function_triton
from .test_attention import _attention_and_lse, _make_attn_inputs, _test_flash_forward_pass, flash_backward_results

#%% Global variables:

_INTERPRET = os.environ.get('TRITON_INTERPRET') == '1'
_DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu' if _INTERPRET else None

_requires_interpret = pytest.mark.skipif(not _INTERPRET, reason="Triton interpreter not active, set env variable 'TRITON_INTERPRET=1'")
_requires_triton = pytest.mark.skipif(_DEVICE is None, reason="Needs a GPU or the Triton interpreter (set env variable 'TRITON_INTERPRET=1')")

#%% Utilities:

def _test_attention_implementations(Nb, Nq, Nk, d, Nh=None, contiguous=True, is_causal=False, Bq=16, Bk=16, autotune=False, device='cpu'):
    '''
    Function to construct random tensors and test the forward and backward passes of the Triton FlashAttention-2 against the course reference.

    Parameters
    ----------
    Nb: int
        Batch size.
    Nq, Nk: int
        Query and key/value sequence lengths.
    d: int
        Head dimension.
    Nh: int or None
        Number of heads; None for 3D inputs of shape (Nb, N, d), otherwise 4D inputs of shape (Nb, Nh, N, d).
    contiguous: bool
        If False, inputs are transposed views whose batch and head dimensions cannot be merged into one stride.
    is_causal: bool
        Apply causal mask if True.
    Bq, Bk: int
        Query and key/value tile sizes; ignored if autotune is True.
    autotune: bool
        If True, the tile sizes come from Triton autotuning.
    device: str
        Device of the input tensors.

    '''
    torch.manual_seed(0)

    def _make(N, requires_grad=True):
        '''Returns a random tensor of shape (Nb, [Nh,] N, d); if not contiguous, a transposed view of a differently laid out tensor.'''
        if contiguous:
            return torch.randn((Nb, N, d) if Nh is None else (Nb, Nh, N, d), device=device, requires_grad=requires_grad)
        shape, dims = ((N, Nb, d), (0, 1)) if Nh is None else ((Nb, N, Nh, d), (1, 2))
        return torch.randn(shape, device=device, requires_grad=requires_grad).transpose(*dims)

    # Initialization:
    Q, K, V = _make(Nq), _make(Nk), _make(Nk)
    dO = _make(Nq, requires_grad=False)
    if not contiguous:          # guard: make sure the non-contiguous path is actually exercised
        assert not any(t.is_contiguous() for t in (Q, K, V, dO))

    # Triton forward and backward passes:
    O = get_flashattention_autograd_function_triton().apply(Q, K, V, is_causal, Bq, Bk, autotune)
    dQ, dK, dV = torch.autograd.grad(O, (Q, K, V), grad_outputs=dO)

    # Reference forward and backward passes:
    O_ref = _attention_and_lse(Q, K, V, is_causal)[0]
    dQ_ref, dK_ref, dV_ref = torch.autograd.grad(O_ref, (Q, K, V), grad_outputs=dO)

    # Compare (course tolerances; fp32 tl.dot uses TF32 on Ampere+ GPUs):
    assert O.shape == Q.shape
    torch.testing.assert_close(O, O_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(dQ, dQ_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(dK, dK_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(dV, dV_ref, rtol=1e-2, atol=1e-2)

#%% Tests:

@_requires_interpret
@pytest.mark.parametrize('is_causal', [False, True])
def test_flash_forward_pass_triton_interpret(is_causal):
    '''Function to test the forward pass with the course helper on CPU for 3D contiguous inputs; the official tests in test_attention.py cover the same on CUDA.'''
    _test_flash_forward_pass(get_flashattention_autograd_function_triton().apply, device='cpu', is_causal=is_causal)


@_requires_interpret
@pytest.mark.parametrize('is_causal', [False, True])
def test_flash_backward_triton_interpret(is_causal):
    '''Function to test the backward pass with the course helpers on CPU for 3D contiguous inputs; the official tests in test_attention.py cover the same on CUDA.'''
    dq_expected, dk_expected, dv_expected = flash_backward_results(lambda *args: _attention_and_lse(*args)[0], is_causal, device='cpu')

    q, k, v, do = _make_attn_inputs(device='cpu')
    get_flashattention_autograd_function_triton().apply(q, k, v, is_causal).backward(do)

    torch.testing.assert_close(dq_expected, q.grad, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(dk_expected, k.grad, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(dv_expected, v.grad, rtol=1e-2, atol=1e-2)


@_requires_triton
@pytest.mark.parametrize('is_causal', [False, True])
@pytest.mark.parametrize('Nh, contiguous', [(None, False), (4, True), (4, False)], ids=['3d-noncontig', '4d-contig', '4d-noncontig'])
def test_flash_triton_layouts(Nh, contiguous, is_causal):
    '''Function to test input layouts not covered by the course tests: 3D non-contiguous, and 4D contiguous and non-contiguous.'''
    _test_attention_implementations(Nb=2, Nq=64, Nk=64, d=32, Nh=Nh, contiguous=contiguous, is_causal=is_causal, device=_DEVICE)


@_requires_triton
@pytest.mark.parametrize('is_causal', [False, True])
@pytest.mark.parametrize('Bq, Bk', [(16, 32), (32, 16)])
def test_flash_triton_mixed_tiles(Bq, Bk, is_causal):
    '''Function to test unequal tile sizes; both orientations make each kernel's outer tile larger in one case and smaller in the other (also checks the causal tile bounds).'''
    _test_attention_implementations(Nb=2, Nq=64, Nk=64, d=32, Nh=4, is_causal=is_causal, Bq=Bq, Bk=Bk, device=_DEVICE)


@_requires_triton
@pytest.mark.parametrize('is_causal', [False, True])
def test_flash_triton_autotune(is_causal, monkeypatch):
    '''Function to test autotuning (smoke test): full config lists on CUDA; under the interpreter, a single mixed config per kernel (the autotuner skips benchmarking with one config).'''
    if _DEVICE == 'cpu':
        configs = [triton.Config({'Q_TILE_SIZE': 32, 'K_TILE_SIZE': 64})]
        for kernel in (_fa2_triton.flash_fwd_kernel_tuned, _fa2_triton.flash_bwd_dK_dV_kernel_tuned, _fa2_triton.flash_bwd_dQ_kernel_tuned):
            monkeypatch.setattr(kernel, 'configs', configs)    # monkey-patch the kernel configs for 'cpu'
    _test_attention_implementations(Nb=2, Nq=128, Nk=128, d=32, Nh=4, is_causal=is_causal, autotune=True, device=_DEVICE)
