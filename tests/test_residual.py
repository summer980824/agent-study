import torch
import pytest

from agent_study.pytorch.residual import ResidualConnection


def test_output_is_the_elementwise_sum_of_inputs():
    residual = ResidualConnection()
    x = torch.randn(2, 5, 4)
    sublayer_output = torch.randn(2, 5, 4)

    output = residual(x, sublayer_output)

    assert torch.allclose(output, x + sublayer_output, atol=1e-6)


def test_output_shape_matches_the_input_shape():
    residual = ResidualConnection()
    x = torch.randn(2, 5, 4)
    sublayer_output = torch.randn(2, 5, 4)

    output = residual(x, sublayer_output)

    assert output.shape == x.shape


def test_gradients_reach_both_inputs():
    residual = ResidualConnection()
    x = torch.randn(2, 5, 4, requires_grad=True)
    sublayer_output = torch.randn(2, 5, 4, requires_grad=True)

    residual(x, sublayer_output).sum().backward()

    assert torch.allclose(x.grad, torch.ones_like(x))
    assert torch.allclose(sublayer_output.grad, torch.ones_like(sublayer_output))

def test_mismatched_shapes_raise_error():
    residual = ResidualConnection()

    x = torch.randn(2, 5, 16)
    sublayer_output = torch.randn(1, 5, 16)

    with pytest.raises(ValueError):
        residual(x, sublayer_output)