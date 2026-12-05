import pytest
import torch
from torch import nn

from agent_study.pytorch.feed_forward import FeedForwardNetwork


def test_layers_match_the_transformer_feed_forward_structure():
    ffn = FeedForwardNetwork(d_model=4, d_ff=8)

    assert isinstance(ffn.linear1, nn.Linear)
    assert ffn.linear1.in_features == 4
    assert ffn.linear1.out_features == 8
    assert isinstance(ffn.activation, nn.ReLU)
    assert isinstance(ffn.linear2, nn.Linear)
    assert ffn.linear2.in_features == 8
    assert ffn.linear2.out_features == 4


@pytest.mark.parametrize(
    "shape",
    [
        (4,),
        (5, 4),
        (2, 5, 4),
        (2, 3, 5, 4),
    ],
)
def test_output_shape_matches_input_shape(shape):
    ffn = FeedForwardNetwork(d_model=4, d_ff=8)
    x = torch.randn(shape)

    output = ffn(x)

    assert output.shape == x.shape


def test_output_matches_explicit_linear_relu_linear_computation():
    torch.manual_seed(0)
    ffn = FeedForwardNetwork(d_model=4, d_ff=8)
    x = torch.randn(2, 5, 4)

    output = ffn(x)
    expected = ffn.linear2(torch.relu(ffn.linear1(x)))

    assert torch.allclose(output, expected, atol=1e-6)


def test_relu_clips_negative_hidden_values():
    ffn = FeedForwardNetwork(d_model=1, d_ff=1)
    with torch.no_grad():
        ffn.linear1.weight.fill_(-1.0)
        ffn.linear1.bias.zero_()
        ffn.linear2.weight.fill_(1.0)
        ffn.linear2.bias.zero_()
    x = torch.tensor([[[1.0]]])

    output = ffn(x)

    assert torch.equal(output, torch.zeros_like(x))


def test_gradients_reach_input_and_both_linear_layers():
    ffn = FeedForwardNetwork(d_model=4, d_ff=8)
    x = torch.randn(2, 5, 4, requires_grad=True)

    ffn(x).sum().backward()

    assert x.grad is not None
    for layer in (ffn.linear1, ffn.linear2):
        assert layer.weight.grad is not None
        assert layer.bias.grad is not None
