"""Unit tests for ``agent_study.pytorch.positional_encoding``.

The sinusoidal table is checked against the formula from *Attention Is All You
Need* (Vaswani et al., 2017), then the module is exercised for the properties
that matter in practice: the table is a buffer rather than a parameter, the
encoding is shared across the batch, the same token at different positions
produces different vectors, and dropout is the only source of randomness.
"""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from agent_study.pytorch.positional_encoding import SinusoidalPositionalEncoding


def expected_table(d_model: int, max_len: int) -> torch.Tensor:
    """The reference table, computed straight from the paper's formulas."""
    position = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model)
    )

    table = torch.zeros(max_len, d_model)
    table[:, 0::2] = torch.sin(position * div_term[: table[:, 0::2].shape[1]])
    table[:, 1::2] = torch.cos(position * div_term[: table[:, 1::2].shape[1]])

    return table.unsqueeze(0)


class TestSinusoidalTable:
    def test_table_shape(self):
        pe = SinusoidalPositionalEncoding(d_model=8, max_len=16)

        # A leading singleton dimension lets the table broadcast over the batch.
        assert pe.pe.shape == (1, 16, 8)

    def test_table_matches_the_paper_formula(self):
        pe = SinusoidalPositionalEncoding(d_model=8, max_len=16)

        assert torch.allclose(pe.pe, expected_table(8, 16), atol=1e-6)

    def test_even_dimensions_are_sine_and_odd_dimensions_are_cosine(self):
        pe = SinusoidalPositionalEncoding(d_model=8, max_len=16)
        position = torch.arange(16, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, 8, 2, dtype=torch.float) * (-math.log(10000.0) / 8)
        )

        assert torch.allclose(pe.pe[0, :, 0::2], torch.sin(position * div_term), atol=1e-6)
        assert torch.allclose(pe.pe[0, :, 1::2], torch.cos(position * div_term), atol=1e-6)

    def test_first_position_is_the_sine_cosine_baseline(self):
        pe = SinusoidalPositionalEncoding(d_model=8, max_len=16)

        # sin(0) = 0 and cos(0) = 1 in every dimension.
        assert torch.allclose(
            pe.pe[0, 0], torch.tensor([0.0, 1.0] * 4), atol=1e-6
        )

    def test_every_value_lies_in_the_cosine_range(self):
        pe = SinusoidalPositionalEncoding(d_model=8, max_len=64)

        assert torch.all(pe.pe >= -1.0)
        assert torch.all(pe.pe <= 1.0)

    def test_the_period_convention_matches_the_inner_product(self):
        # The period of dimension i is 2 * pi * 10000^(2i/d_model) positions,
        # so an offset of m positions is 2 * pi * m / period radians. Using
        # m / period instead would be off by a factor of 2 * pi.
        pe = SinusoidalPositionalEncoding(d_model=8, max_len=64)

        for dimension in range(0, 8, 2):
            period = 2 * math.pi * 10000 ** (dimension / 8)
            for offset in (1, 5, 13):
                here = pe.pe[0, 10, dimension : dimension + 2]
                there = pe.pe[0, 10 + offset, dimension : dimension + 2]

                assert torch.allclose(
                    torch.dot(here, there),
                    torch.tensor(math.cos(2 * math.pi * offset / period)),
                    atol=1e-5,
                )

    def test_high_dimensions_vary_slower_than_low_dimensions(self):
        pe = SinusoidalPositionalEncoding(d_model=8, max_len=64)
        steps = (pe.pe[0, 1:] - pe.pe[0, :-1]).abs()

        # The first frequency is 10000^0 = 1, the last is 10000^(6/8) = 1000,
        # so the low dimensions must move further from one position to the next.
        assert steps[:, 0].mean() > steps[:, -1].mean()

    def test_relative_offset_is_recoverable_from_the_inner_product(self):
        pe = SinusoidalPositionalEncoding(d_model=8, max_len=64)

        # Each (sin, cos) pair of one dimension satisfies
        # <PE(pos), PE(pos + m)> = cos(m * div_term), which depends on the
        # offset m only -- this is what lets attention see relative distance.
        # The period of that dimension is 2 * pi / div_term positions.
        for dimension in range(0, 8, 2):
            div_term = 10000 ** (-dimension / 8)
            for offset in (1, 5, 13):
                here = pe.pe[0, 10, dimension : dimension + 2]
                there = pe.pe[0, 10 + offset, dimension : dimension + 2]

                assert torch.allclose(
                    torch.dot(here, there),
                    torch.tensor(math.cos(offset * div_term)),
                    atol=1e-5,
                )

    def test_positions_are_all_different(self):
        pe = SinusoidalPositionalEncoding(d_model=8, max_len=32)

        for i in range(31):
            assert not torch.allclose(pe.pe[0, i], pe.pe[0, i + 1])


class TestBufferRegistration:
    def test_table_is_a_buffer_and_not_a_parameter(self):
        pe = SinusoidalPositionalEncoding(d_model=8, max_len=16)

        assert list(pe.named_parameters()) == []
        assert [name for name, _ in pe.named_buffers()] == ["pe"]
        assert not pe.pe.requires_grad

    def test_table_is_part_of_the_state_dict(self):
        pe = SinusoidalPositionalEncoding(d_model=8, max_len=16)

        assert "pe" in pe.state_dict()
        assert pe.state_dict()["pe"].shape == (1, 16, 8)

    def test_table_survives_a_state_dict_round_trip(self):
        pe = SinusoidalPositionalEncoding(d_model=8, max_len=16)
        restored = SinusoidalPositionalEncoding(d_model=8, max_len=16)

        restored.load_state_dict(pe.state_dict())

        assert torch.allclose(restored.pe, pe.pe)

    def test_the_table_is_not_updated_by_an_optimizer(self):
        # The module owns no parameters at all, so an optimizer has nothing to
        # step; the table must come out of the step untouched.
        embedding = nn.Embedding(10, 8)
        pe = SinusoidalPositionalEncoding(d_model=8, max_len=16, dropout=0.0)
        optimizer = torch.optim.SGD(embedding.parameters(), lr=0.5)
        before = pe.pe.clone()

        pe(embedding(torch.tensor([[1, 2, 3]]))).sum().backward()
        optimizer.step()

        assert torch.equal(pe.pe, before)


class TestForward:
    def test_output_shape_matches_the_input_shape(self):
        pe = SinusoidalPositionalEncoding(d_model=8, max_len=16)
        x = torch.randn(2, 5, 8)

        assert pe(x).shape == x.shape

    def test_output_is_the_input_plus_the_position_table(self):
        pe = SinusoidalPositionalEncoding(d_model=8, max_len=16, dropout=0.0)
        x = torch.randn(2, 5, 8)

        output = pe(x)

        assert torch.allclose(output, x + pe.pe[:, :5], atol=1e-6)

    def test_only_the_first_positions_of_the_table_are_used(self):
        pe = SinusoidalPositionalEncoding(d_model=8, max_len=16, dropout=0.0)
        x = torch.randn(1, 3, 8)

        output = pe(x)

        assert torch.allclose(output[0, 0], x[0, 0] + pe.pe[0, 0], atol=1e-6)
        assert torch.allclose(output[0, 2], x[0, 2] + pe.pe[0, 2], atol=1e-6)

    def test_the_encoding_is_shared_across_the_batch(self):
        pe = SinusoidalPositionalEncoding(d_model=8, max_len=16, dropout=0.0)
        x = torch.randn(3, 4, 8)

        position_part = pe(x) - x

        assert torch.allclose(position_part[0], position_part[1], atol=1e-6)
        assert torch.allclose(position_part[1], position_part[2], atol=1e-6)

    def test_the_same_token_at_different_positions_gets_different_vectors(self):
        pe = SinusoidalPositionalEncoding(d_model=8, max_len=16, dropout=0.0)
        # One single vector repeated: the four rows are the embedding of the
        # very same token, so any difference in the output comes from the
        # position encoding alone.
        token = torch.randn(1, 1, 8)
        x = token.expand(1, 4, 8).clone()

        output = pe(x)

        for i in range(3):
            assert not torch.allclose(output[0, i], output[0, i + 1])

    def test_the_difference_between_two_positions_is_exactly_the_table_difference(self):
        pe = SinusoidalPositionalEncoding(d_model=8, max_len=16, dropout=0.0)
        token = torch.randn(1, 1, 8)
        x = token.expand(1, 4, 8).clone()

        output = pe(x)

        # Same input vector, so output[i] - output[j] must equal pe[i] - pe[j]:
        # the position table is the only thing that differs.
        assert torch.allclose(output[0, 3] - output[0, 1], pe.pe[0, 3] - pe.pe[0, 1], atol=1e-6)

    def test_identical_positions_would_give_identical_outputs(self):
        # The control for the test above: without the position encoding the
        # four rows would stay equal, so the differences above are really
        # caused by the table and not by the input.
        token = torch.randn(1, 1, 8)
        x = token.expand(1, 4, 8).clone()

        assert torch.allclose(x[0, 0], x[0, 3])

    def test_different_tokens_at_the_same_position_differ(self):
        pe = SinusoidalPositionalEncoding(d_model=8, max_len=16, dropout=0.0)
        x = torch.randn(2, 4, 8)

        output = pe(x)

        assert not torch.allclose(output[0, 0], output[1, 0])

    def test_output_is_deterministic_in_eval_mode(self):
        pe = SinusoidalPositionalEncoding(d_model=8, max_len=16)
        pe.eval()
        x = torch.randn(2, 4, 8)

        assert torch.equal(pe(x), pe(x))

    def test_dropout_is_active_in_training_mode(self):
        torch.manual_seed(0)
        pe = SinusoidalPositionalEncoding(d_model=8, max_len=16, dropout=0.5)
        x = torch.randn(2, 4, 8)

        assert pe.training
        assert not torch.equal(pe(x), pe(x))

    def test_dropout_is_disabled_in_eval_mode(self):
        torch.manual_seed(0)
        pe = SinusoidalPositionalEncoding(d_model=8, max_len=16, dropout=0.5)
        x = torch.randn(2, 4, 8)
        pe.eval()

        assert torch.equal(pe(x), pe(x))
        assert torch.allclose(pe(x), x + pe.pe[:, :4], atol=1e-6)

    def test_gradients_reach_the_input_but_not_the_table(self):
        pe = SinusoidalPositionalEncoding(d_model=8, max_len=16, dropout=0.0)
        x = torch.randn(2, 4, 8, requires_grad=True)

        pe(x).sum().backward()

        assert x.grad is not None
        assert x.grad.abs().sum() > 0
        assert pe.pe.grad is None

    def test_subtracting_the_input_recovers_the_table_within_float32_rounding(self):
        # (x + pe) - x only recovers pe to within about one ULP, so the
        # comparison needs an explicit tolerance.
        pe = SinusoidalPositionalEncoding(d_model=8, max_len=16, dropout=0.0)

        for seed in range(10):
            torch.manual_seed(seed)
            embedding = nn.Embedding(10, 8)
            x = embedding(torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]]))

            position_part = pe(x) - x

            assert torch.allclose(
                position_part,
                pe.pe[:, :4].expand_as(position_part),
                atol=1e-6,
            )
            assert torch.allclose(position_part[0], position_part[1], atol=1e-6)

    def test_the_default_allclose_tolerance_is_insufficient_for_near_zero_dimensions(self):
        # Why the tolerance above is needed: the later dimensions hold values
        # close to zero, so allclose's rtol leaves almost no room, while the
        # rounding error of (x + pe) - x does not shrink with the value.
        # (Entries that are exactly zero are safe -- x + 0 - x is exact -- so
        # the trouble is with values that are small but not zero.)
        pe = SinusoidalPositionalEncoding(d_model=8, max_len=16)
        table = pe.pe[0, :4]

        near_zero = table.abs() < 0.01
        tolerance = 1e-8 + 1e-5 * table.abs()

        assert near_zero.any()
        assert tolerance[near_zero].min() <= 1e-8

    def test_a_sequence_longer_than_max_len_is_rejected(self):
        pe = SinusoidalPositionalEncoding(d_model=8, max_len=16)
        x = torch.randn(2, 20, 8)

        with pytest.raises(ValueError, match="exceeds max_len"):
            pe(x)

    def test_an_odd_d_model_is_supported(self):
        # An odd d_model leaves the last sine column without a cosine partner;
        # the table must still be built and stay consistent with the formulas.
        pe = SinusoidalPositionalEncoding(d_model=7, max_len=16)

        assert pe.pe.shape == (1, 16, 7)
        assert torch.allclose(pe.pe, expected_table(7, 16), atol=1e-6)

    def test_an_odd_d_model_keeps_the_frequency_order(self):
        pe = SinusoidalPositionalEncoding(d_model=7, max_len=16)
        steps = (pe.pe[0, 1:] - pe.pe[0, :-1]).abs()

        # The sine columns still run from the highest to the lowest frequency.
        assert steps[:, 0].mean() > steps[:, 2].mean()
        assert steps[:, 2].mean() > steps[:, 4].mean()

    def test_an_odd_d_model_produces_a_usable_output(self):
        pe = SinusoidalPositionalEncoding(d_model=7, max_len=16, dropout=0.0)
        x = torch.randn(2, 4, 7)

        output = pe(x)

        assert output.shape == (2, 4, 7)
        assert torch.allclose(output, x + pe.pe[:, :4], atol=1e-6)

    def test_invalid_arguments_are_rejected(self):
        with pytest.raises(ValueError, match="d_model must be positive"):
            SinusoidalPositionalEncoding(d_model=0, max_len=16)
        with pytest.raises(ValueError, match="max_len must be positive"):
            SinusoidalPositionalEncoding(d_model=8, max_len=0)
        with pytest.raises(ValueError, match="dropout must be"):
            SinusoidalPositionalEncoding(d_model=8, max_len=16, dropout=1.0)

    def test_a_feature_size_that_does_not_match_d_model_is_rejected(self):
        pe = SinusoidalPositionalEncoding(d_model=8, max_len=16)
        x = torch.randn(2, 4, 6)

        with pytest.raises(ValueError, match="does not match d_model"):
            pe(x)

    def test_a_two_dimensional_input_is_rejected(self):
        pe = SinusoidalPositionalEncoding(d_model=8, max_len=16)
        x = torch.randn(4, 8)

        with pytest.raises(ValueError, match="expected a 3D input"):
            pe(x)

    def test_the_output_dtype_matches_the_input_dtype(self):
        pe = SinusoidalPositionalEncoding(d_model=8, max_len=16, dropout=0.0)

        for dtype in (torch.float16, torch.float32, torch.float64):
            x = torch.randn(2, 4, 8).to(dtype)

            assert pe(x).dtype == dtype

    def test_the_output_follows_the_input_device(self):
        pe = SinusoidalPositionalEncoding(d_model=8, max_len=16, dropout=0.0)
        x = torch.randn(2, 4, 8)

        assert pe(x).device == x.device

    def test_it_works_as_a_drop_in_layer_inside_a_model(self):
        embedding = nn.Embedding(10, 8)
        pe = SinusoidalPositionalEncoding(d_model=8, max_len=16, dropout=0.0)
        model = nn.Sequential(embedding, pe)
        token_ids = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]])

        output = model(token_ids)

        assert output.shape == (2, 4, 8)
        assert torch.allclose(output, embedding(token_ids) + pe.pe[:, :4], atol=1e-6)
