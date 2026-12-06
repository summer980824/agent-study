import pytest
import torch

from agent_study.pytorch.attention import causal_mask
from agent_study.pytorch.block import TransformerBlock


@pytest.mark.parametrize("shape", [(5, 8), (2, 5, 8)])
def test_output_shape_matches_input_shape(shape):
    block = TransformerBlock(d_model=8, num_heads=2, d_ff=16)
    x = torch.randn(shape)

    output = block(x)

    assert output.shape == x.shape


def test_forward_matches_explicit_pre_ln_computation():
    torch.manual_seed(0)
    block = TransformerBlock(d_model=8, num_heads=2, d_ff=16)
    x = torch.randn(2, 5, 8)

    normalized = block.norm1(x)
    attn_output, _ = block.mha(normalized, normalized, normalized)
    after_attention = x + attn_output
    normalized = block.norm2(after_attention)
    ffn_output = block.ffn(normalized)
    expected = after_attention + ffn_output

    output = block(x)

    assert torch.allclose(output, expected, atol=1e-6)


def test_causal_mask_prevents_prefix_outputs_from_depending_on_future_tokens():
    torch.manual_seed(1)
    block = TransformerBlock(d_model=8, num_heads=2, d_ff=16)
    x = torch.randn(1, 5, 8)
    changed_x = x.clone()
    changed_x[:, 3:] = torch.randn(1, 2, 8)
    mask = causal_mask(5)

    output = block(x, mask=mask)
    changed_output = block(changed_x, mask=mask)

    assert torch.allclose(output[:, :3], changed_output[:, :3], atol=1e-6)
    assert not torch.allclose(output[:, 3:], changed_output[:, 3:], atol=1e-6)


def test_gradients_reach_the_input_and_all_block_parameters():
    torch.manual_seed(2)
    block = TransformerBlock(d_model=8, num_heads=2, d_ff=16)
    x = torch.randn(2, 5, 8, requires_grad=True)

    output = block(x, mask=causal_mask(5))
    output.sum().backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    for parameter in block.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
