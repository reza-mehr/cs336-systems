'''
This file contains the code to test the Triton implementation of FlashAttention2 in interpreter mode.

'''
#%% Imports:

import os
import pytest
import torch

from .test_attention import _test_flash_forward_pass, flash_backward_results, _attention_and_lse, _make_attn_inputs
from .adapters import get_flashattention_autograd_function_triton

#%% Global variables:

pytestmark = pytest.mark.skipif(
    not os.environ.get('TRITON_INTERPRET') == '1',
    reason="Triton interpreter not active, set env variable 'TRITON_INTERPRET=1'",
)

#%% Tests:

@pytest.mark.parametrize("is_causal", [False, True])
def test_flash_forward_pass_triton_interpret(is_causal):
    _test_flash_forward_pass(get_flashattention_autograd_function_triton().apply, device="cpu", is_causal=is_causal)


@pytest.mark.parametrize("is_causal", [False, True])
def test_flash_backward_triton_interpret(is_causal):
    dq_expected, dk_expected, dv_expected = flash_backward_results(lambda *args: _attention_and_lse(*args)[0], is_causal, device="cpu")

    q, k, v, do = _make_attn_inputs(device="cpu")
    get_flashattention_autograd_function_triton().apply(q, k, v, is_causal).backward(do)

    torch.testing.assert_close(dq_expected, q.grad, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(dk_expected, k.grad, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(dv_expected, v.grad, rtol=1e-2, atol=1e-2)
