"""Unit tests for ``agent_study.pytorch.attention``.

Each function is tested on its own — ``simple_attention``, ``self_attention``,
``scaled_dot_product_attention`` and ``causal_mask`` — plus the invariants
that make attention *causal*: masked positions receive exactly zero weight,
visible weights still sum to one, and an output row never changes when the
values it is forbidden to see change.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from agent_study.pytorch.attention import (
    MultiHeadAttention,
    causal_mask,
    scaled_dot_product_attention,
    self_attention,
    simple_attention,
)


class TestSimpleAttention:
    def test_output_and_weight_shapes(self):
        query = torch.randn(2, 5, 8)
        key = torch.randn(2, 5, 8)
        value = torch.randn(2, 5, 3)

        output, weights = simple_attention(query, key, value)

        assert weights.shape == (2, 5, 5)
        assert output.shape == (2, 5, 3)

    def test_weights_are_a_probability_distribution_over_keys(self):
        query = torch.randn(2, 5, 8)
        key = torch.randn(2, 5, 8)
        value = torch.randn(2, 5, 8)

        _, weights = simple_attention(query, key, value)

        assert torch.allclose(
            weights.sum(dim=-1),
            torch.ones(2, 5),
            atol=1e-6,
        )
        assert torch.all(weights >= 0)

    def test_output_is_the_weighted_sum_of_values(self):
        query = torch.randn(1, 3, 4)
        key = torch.randn(1, 3, 4)
        value = torch.randn(1, 3, 4)

        output, weights = simple_attention(query, key, value)

        assert torch.allclose(output, weights @ value, atol=1e-6)

    def test_matches_explicit_formula(self):
        query = torch.randn(1, 3, 4)
        key = torch.randn(1, 3, 4)
        value = torch.randn(1, 3, 4)

        output, weights = simple_attention(query, key, value)

        scores = query @ key.transpose(-2, -1)
        expected_weights = torch.softmax(scores, dim=-1)

        assert torch.allclose(weights, expected_weights, atol=1e-6)
        assert torch.allclose(output, expected_weights @ value, atol=1e-6)

    def test_does_not_scale_scores(self):
        # Scaling is what distinguishes simple_attention from the scaled
        # variant, so the two must disagree on identical inputs.
        query = torch.tensor([[[1.0, 0.0]]])
        key = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
        value = torch.eye(2).reshape(1, 2, 2)

        _, unscaled = simple_attention(query, key, value)
        _, scaled = scaled_dot_product_attention(query, key, value)

        assert not torch.allclose(unscaled, scaled)
        # softmax([1, 0]) concentrates more than softmax([1/sqrt(2), 0]).
        assert unscaled[0, 0, 0] > scaled[0, 0, 0]

    def test_batch_entries_are_independent(self):
        query = torch.randn(2, 4, 6)
        key = torch.randn(2, 4, 6)
        value = torch.randn(2, 4, 6)

        _, batched = simple_attention(query, key, value)
        _, single = simple_attention(query[0:1], key[0:1], value[0:1])

        assert torch.allclose(batched[0], single[0], atol=1e-6)

    def test_permuting_keys_permutes_weight_columns_and_leaves_output_unchanged(self):
        query = torch.randn(1, 3, 4)
        key = torch.randn(1, 3, 4)
        value = torch.randn(1, 3, 4)
        perm = torch.tensor([2, 0, 1])

        output, weights = simple_attention(query, key, value)
        permuted_output, permuted_weights = simple_attention(
            query, key[:, perm], value[:, perm]
        )

        # Columns follow the keys, but the weighted sum over a consistently
        # permuted (key, value) pair is invariant.
        assert torch.allclose(permuted_weights, weights[:, :, perm], atol=1e-6)
        assert torch.allclose(permuted_output, output, atol=1e-6)

    def test_single_key_gives_full_weight_to_that_key(self):
        query = torch.randn(1, 1, 4)
        key = torch.randn(1, 1, 4)
        value = torch.randn(1, 1, 4)

        output, weights = simple_attention(query, key, value)

        assert torch.allclose(weights, torch.ones(1, 1, 1))
        assert torch.allclose(output, value)

    def test_accepts_a_two_dimensional_input(self):
        query = torch.randn(5, 8)
        key = torch.randn(5, 8)
        value = torch.randn(5, 8)

        output, weights = simple_attention(query, key, value)

        assert weights.shape == (5, 5)
        assert output.shape == (5, 8)


class TestSelfAttention:
    def test_projects_then_applies_simple_attention(self):
        x = torch.randn(2, 5, 8)
        w_q = torch.randn(8, 4)
        w_k = torch.randn(8, 4)
        w_v = torch.randn(8, 6)

        output, weights = self_attention(x, w_q, w_k, w_v)
        expected_output, expected_weights = simple_attention(
            x @ w_q,
            x @ w_k,
            x @ w_v,
        )

        assert weights.shape == (2, 5, 5)
        assert output.shape == (2, 5, 6)
        assert torch.allclose(weights, expected_weights, atol=1e-6)
        assert torch.allclose(output, expected_output, atol=1e-6)

    def test_identity_projections_reduce_to_simple_attention(self):
        x = torch.randn(2, 4, 8)
        identity = torch.eye(8)

        output, weights = self_attention(x, identity, identity, identity)
        expected_output, expected_weights = simple_attention(x, x, x)

        assert torch.allclose(weights, expected_weights, atol=1e-6)
        assert torch.allclose(output, expected_output, atol=1e-6)

    def test_accepts_a_two_dimensional_input(self):
        x = torch.randn(5, 8)
        w_q = torch.randn(8, 8)
        w_k = torch.randn(8, 8)
        w_v = torch.randn(8, 8)

        output, weights = self_attention(x, w_q, w_k, w_v)

        assert weights.shape == (5, 5)
        assert output.shape == (5, 8)


class TestScaledDotProductAttention:
    def test_output_and_weight_shapes(self):
        query = torch.randn(2, 5, 8)
        key = torch.randn(2, 5, 8)
        value = torch.randn(2, 5, 3)

        output, weights = scaled_dot_product_attention(query, key, value)

        assert weights.shape == (2, 5, 5)
        assert output.shape == (2, 5, 3)

    def test_scores_are_divided_by_the_square_root_of_d_k(self):
        query = torch.randn(1, 3, 8)
        key = torch.randn(1, 3, 8)
        value = torch.randn(1, 3, 8)

        _, weights = scaled_dot_product_attention(query, key, value)

        scores = query @ key.transpose(-2, -1) / (8 ** 0.5)
        expected_weights = torch.softmax(scores, dim=-1)

        assert torch.allclose(weights, expected_weights, atol=1e-6)

    def test_scaling_uses_key_dimension_not_value_dimension(self):
        query = torch.randn(1, 2, 4)
        key = torch.randn(1, 2, 4)
        value = torch.randn(1, 2, 16)

        _, weights = scaled_dot_product_attention(query, key, value)

        expected = torch.softmax(query @ key.transpose(-2, -1) / (4 ** 0.5), dim=-1)

        assert torch.allclose(weights, expected, atol=1e-6)

    def test_weights_sum_to_one_without_a_mask(self):
        query = torch.randn(2, 5, 8)
        key = torch.randn(2, 5, 8)
        value = torch.randn(2, 5, 8)

        _, weights = scaled_dot_product_attention(query, key, value)

        assert torch.allclose(weights.sum(dim=-1), torch.ones(2, 5), atol=1e-6)

    def test_mask_must_be_boolean(self):
        query = torch.randn(1, 3, 4)
        key = torch.randn(1, 3, 4)
        value = torch.randn(1, 3, 4)

        with pytest.raises(TypeError, match="mask must be a boolean tensor"):
            scaled_dot_product_attention(query, key, value, mask=torch.ones(3, 3))

    def test_integer_mask_is_rejected(self):
        query = torch.randn(1, 3, 4)
        key = torch.randn(1, 3, 4)
        value = torch.randn(1, 3, 4)

        with pytest.raises(TypeError):
            scaled_dot_product_attention(query, key, value, mask=torch.ones(3, 3, dtype=torch.int64))

    def test_masked_positions_receive_exactly_zero_weight(self):
        query = torch.randn(1, 4, 8)
        key = torch.randn(1, 4, 8)
        value = torch.randn(1, 4, 8)
        mask = torch.tensor(
            [
                [True, False, False, False],
                [True, True, False, False],
                [True, True, True, False],
                [True, True, True, True],
            ]
        )

        _, weights = scaled_dot_product_attention(query, key, value, mask=mask)

        assert torch.all(torch.triu(weights, diagonal=1) == 0)

    def test_visible_weights_still_sum_to_one_under_a_mask(self):
        query = torch.randn(1, 4, 8)
        key = torch.randn(1, 4, 8)
        value = torch.randn(1, 4, 8)

        _, weights = scaled_dot_product_attention(
            query, key, value, mask=causal_mask(4)
        )

        assert torch.allclose(weights.sum(dim=-1), torch.ones(1, 4), atol=1e-6)

    def test_an_all_true_mask_matches_the_unmasked_result(self):
        query = torch.randn(1, 3, 4)
        key = torch.randn(1, 3, 4)
        value = torch.randn(1, 3, 4)

        masked_output, masked_weights = scaled_dot_product_attention(
            query, key, value, mask=torch.ones(3, 3, dtype=torch.bool)
        )
        output, weights = scaled_dot_product_attention(query, key, value)

        assert torch.equal(masked_weights, weights)
        assert torch.allclose(masked_output, output, atol=1e-6)

    def test_mask_is_shared_across_the_batch(self):
        query = torch.randn(2, 3, 4)
        key = torch.randn(2, 3, 4)
        value = torch.randn(2, 3, 4)
        mask = causal_mask(3)

        _, weights = scaled_dot_product_attention(query, key, value, mask=mask)

        # The weights themselves differ per batch element (different q/k),
        # but the visibility pattern must be identical and causal.
        pattern = weights > 0

        assert torch.equal(pattern[0], pattern[1])
        assert torch.equal(pattern[0], causal_mask(3))

    def test_a_masked_row_keeps_only_its_visible_keys(self):
        query = torch.randn(1, 2, 4)
        key = torch.randn(1, 2, 4)
        value = torch.randn(1, 2, 4)
        mask = torch.tensor([[True, False], [True, True]])

        _, weights = scaled_dot_product_attention(query, key, value, mask=mask)

        assert torch.allclose(weights[0, 0], torch.tensor([1.0, 0.0]))

    def test_output_shape_matches_value_shape(self):
        query = torch.randn(1, 3, 4)
        key = torch.randn(1, 3, 4)
        value = torch.randn(1, 3, 9)

        output, _ = scaled_dot_product_attention(query, key, value)

        assert output.shape == value.shape

    def test_a_fully_masked_row_produces_nan(self):
        # Known limitation: softmax over an all -inf row is undefined.
        # Pinned here so the behaviour is not changed silently.
        query = torch.randn(1, 3, 4)
        key = torch.randn(1, 3, 4)
        value = torch.randn(1, 3, 4)
        mask = torch.ones(3, 3, dtype=torch.bool)
        mask[0] = False

        _, weights = scaled_dot_product_attention(query, key, value, mask=mask)

        assert torch.isnan(weights[0, 0]).all()


class TestCausalMask:
    def test_shape_and_dtype(self):
        mask = causal_mask(4)

        assert mask.shape == (4, 4)
        assert mask.dtype == torch.bool

    def test_matches_the_expected_lower_triangular_matrix(self):
        expected = torch.tensor(
            [
                [True, False, False, False],
                [True, True, False, False],
                [True, True, True, False],
                [True, True, True, True],
            ]
        )

        assert torch.equal(causal_mask(4), expected)

    def test_entry_is_true_exactly_when_key_is_not_in_the_future(self):
        seq_len = 5
        mask = causal_mask(seq_len)

        for i in range(seq_len):
            for j in range(seq_len):
                assert bool(mask[i, j]) == (j <= i)

    def test_diagonal_is_always_visible(self):
        mask = causal_mask(6)

        assert torch.all(torch.diagonal(mask))

    def test_upper_triangle_is_always_blocked(self):
        mask = causal_mask(6)

        assert torch.all(torch.triu(mask, diagonal=1) == False)

    def test_single_position_mask_allows_only_itself(self):
        assert torch.equal(causal_mask(1), torch.tensor([[True]]))

    def test_accepts_a_device_argument(self):
        mask = causal_mask(3, device=torch.device("cpu"))

        assert mask.device.type == "cpu"
        assert torch.equal(mask, causal_mask(3))

    def test_mask_applied_to_attention_blocks_the_future(self):
        query = torch.randn(1, 4, 8)
        key = torch.randn(1, 4, 8)
        value = torch.randn(1, 4, 8)

        _, weights = scaled_dot_product_attention(
            query, key, value, mask=causal_mask(4)
        )

        # Row i may only distribute mass over columns 0..i.
        for i in range(4):
            assert torch.all(weights[0, i, i + 1:] == 0)

    def test_output_never_depends_on_values_it_cannot_see(self):
        # The defining property of causality: changing a future value must
        # leave every past output untouched.
        torch.manual_seed(42)
        query = torch.randn(1, 4, 8)
        key = torch.randn(1, 4, 8)
        value = torch.randn(1, 4, 8)
        mask = causal_mask(4)

        changed_value = value.clone()
        changed_value[0, 2:] = torch.randn(2, 8)

        output, _ = scaled_dot_product_attention(query, key, value, mask=mask)
        changed_output, _ = scaled_dot_product_attention(
            query, key, changed_value, mask=mask
        )

        assert torch.allclose(output[:, :2], changed_output[:, :2], atol=1e-6)
        assert not torch.allclose(output[:, 2:], changed_output[:, 2:], atol=1e-6)


class TestMultiHeadAttention:
    def test_output_and_weight_shapes(self):
        attn = MultiHeadAttention(d_model=8, num_heads=2)
        x = torch.randn(2, 5, 8)

        output, weights = attn(x, x, x)

        assert output.shape == (2, 5, 8)
        assert weights.shape == (2, 2, 5, 5)

    def test_d_model_must_be_divisible_by_num_heads(self):
        with pytest.raises(ValueError, match="d_model must be divisible by num_heads"):
            MultiHeadAttention(d_model=8, num_heads=3)

    def test_projections_map_d_model_to_d_model(self):
        attn = MultiHeadAttention(d_model=8, num_heads=2)

        assert attn.w_q.in_features == 8
        assert attn.w_q.out_features == 8
        assert attn.w_k.in_features == 8
        assert attn.w_v.out_features == 8

    def test_matches_manual_per_head_computation(self):
        torch.manual_seed(0)
        attn = MultiHeadAttention(d_model=8, num_heads=2)
        query = torch.randn(2, 5, 8)
        key = torch.randn(2, 7, 8)
        value = torch.randn(2, 7, 8)

        output, weights = attn(query, key, value)

        q = attn.w_q(query).view(2, 5, 2, 4).transpose(1, 2)
        k = attn.w_k(key).view(2, 7, 2, 4).transpose(1, 2)
        v = attn.w_v(value).view(2, 7, 2, 4).transpose(1, 2)
        scores = q @ k.transpose(-2, -1) / (4 ** 0.5)
        expected_weights = torch.softmax(scores, dim=-1)
        merged = (expected_weights @ v).transpose(1, 2).reshape(2, 5, 8)
        expected_output = attn.out_proj(merged)

        assert weights.shape == (2, 2, 5, 7)
        assert torch.allclose(weights, expected_weights, atol=1e-6)
        assert torch.allclose(output, expected_output, atol=1e-6)

    def test_each_head_weights_sum_to_one(self):
        attn = MultiHeadAttention(d_model=8, num_heads=2)
        x = torch.randn(2, 5, 8)

        _, weights = attn(x, x, x)

        assert torch.allclose(weights.sum(dim=-1), torch.ones(2, 2, 5), atol=1e-6)

    def test_heads_attend_differently(self):
        torch.manual_seed(1)
        attn = MultiHeadAttention(d_model=8, num_heads=2)
        x = torch.randn(1, 4, 8)

        _, weights = attn(x, x, x)

        # Each head owns its own projection, so the heads must not collapse
        # into one repeated distribution.
        assert not torch.allclose(weights[0, 0], weights[0, 1])

    def test_mask_must_be_boolean(self):
        attn = MultiHeadAttention(d_model=8, num_heads=2)
        x = torch.randn(1, 3, 8)

        with pytest.raises(TypeError, match="mask must be a boolean tensor"):
            attn(x, x, x, mask=torch.ones(3, 3))

    def test_causal_mask_blocks_the_future_in_every_head(self):
        attn = MultiHeadAttention(d_model=8, num_heads=2)
        x = torch.randn(1, 4, 8)

        _, weights = attn(x, x, x, mask=causal_mask(4))

        assert torch.all(torch.triu(weights, diagonal=1) == 0)
        assert torch.allclose(weights.sum(dim=-1), torch.ones(1, 2, 4), atol=1e-6)

    def test_output_does_not_depend_on_masked_future_tokens(self):
        torch.manual_seed(2)
        attn = MultiHeadAttention(d_model=8, num_heads=2)
        x = torch.randn(1, 4, 8)
        changed_x = x.clone()
        changed_x[:, 2:] = torch.randn(1, 2, 8)

        output, _ = attn(x, x, x, mask=causal_mask(4))
        changed_output, _ = attn(changed_x, changed_x, changed_x, mask=causal_mask(4))

        assert torch.allclose(output[:, :2], changed_output[:, :2], atol=1e-6)

    def test_accepts_a_two_dimensional_input(self):
        attn = MultiHeadAttention(d_model=8, num_heads=2)
        x = torch.randn(5, 8)

        output, weights = attn(x, x, x)

        assert output.shape == (5, 8)
        assert weights.shape == (2, 5, 5)

    def test_gradients_reach_the_projections_and_the_inputs(self):
        attn = MultiHeadAttention(d_model=8, num_heads=2)
        query = torch.randn(2, 5, 8, requires_grad=True)
        key = torch.randn(2, 7, 8, requires_grad=True)
        value = torch.randn(2, 7, 8, requires_grad=True)

        output, _ = attn(query, key, value)
        output.sum().backward()

        assert query.grad is not None
        assert key.grad is not None
        assert value.grad is not None
        assert attn.w_q.weight.grad is not None
        assert attn.w_k.weight.grad is not None
        assert attn.w_v.weight.grad is not None


class TestMultiHeadAttentionOutputProjection:
    def test_out_proj_is_a_linear_layer_over_d_model(self):
        attn = MultiHeadAttention(d_model=8, num_heads=2)

        assert isinstance(attn.out_proj, nn.Linear)
        assert attn.out_proj.in_features == 8
        assert attn.out_proj.out_features == 8

    def test_out_proj_keeps_the_output_shape(self):
        attn = MultiHeadAttention(d_model=8, num_heads=2)
        query = torch.randn(2, 5, 8)
        key = torch.randn(2, 7, 8)

        output, weights = attn(query, key, key)

        assert output.shape == (2, 5, 8)
        assert weights.shape == (2, 2, 5, 7)

    def test_identity_out_proj_reduces_to_the_concatenated_heads(self):
        torch.manual_seed(0)
        attn = MultiHeadAttention(d_model=8, num_heads=2)
        x = torch.randn(2, 5, 8)

        with torch.no_grad():
            attn.out_proj.weight.copy_(torch.eye(8))
            attn.out_proj.bias.zero_()

        output, weights = attn(x, x, x)

        q = attn.w_q(x).view(2, 5, 2, 4).transpose(1, 2)
        k = attn.w_k(x).view(2, 5, 2, 4).transpose(1, 2)
        v = attn.w_v(x).view(2, 5, 2, 4).transpose(1, 2)
        scores = q @ k.transpose(-2, -1) / (4 ** 0.5)
        expected_weights = torch.softmax(scores, dim=-1)
        expected_output = (expected_weights @ v).transpose(1, 2).reshape(2, 5, 8)

        assert torch.allclose(weights, expected_weights, atol=1e-6)
        assert torch.allclose(output, expected_output, atol=1e-6)

    def test_out_proj_does_not_change_the_attention_weights(self):
        torch.manual_seed(1)
        attn = MultiHeadAttention(d_model=8, num_heads=2)
        x = torch.randn(1, 4, 8)

        _, weights_before = attn(x, x, x)

        with torch.no_grad():
            attn.out_proj.weight.mul_(3.0)
            attn.out_proj.bias.add_(1.0)

        _, weights_after = attn(x, x, x)

        assert torch.equal(weights_before, weights_after)

    def test_out_proj_can_route_information_across_heads(self):
        torch.manual_seed(2)
        attn = MultiHeadAttention(d_model=8, num_heads=2)
        x = torch.randn(1, 3, 8)

        # Route the first head into the second half of the output and drop
        # everything else: a projection that cannot mix heads cannot do this.
        with torch.no_grad():
            attn.out_proj.weight.zero_()
            attn.out_proj.bias.zero_()
            attn.out_proj.weight[4:, 0:4] = torch.eye(4)

        output, _ = attn(x, x, x)

        q = attn.w_q(x).view(1, 3, 2, 4).transpose(1, 2)
        k = attn.w_k(x).view(1, 3, 2, 4).transpose(1, 2)
        v = attn.w_v(x).view(1, 3, 2, 4).transpose(1, 2)
        scores = q[:, 0] @ k[:, 0].transpose(-2, -1) / (4 ** 0.5)
        first_head = torch.softmax(scores, dim=-1) @ v[:, 0]

        assert torch.allclose(output[0, :, :4], torch.zeros(1, 3, 4), atol=1e-6)
        assert torch.allclose(output[0, :, 4:], first_head, atol=1e-6)

    def test_out_proj_receives_gradients(self):
        attn = MultiHeadAttention(d_model=8, num_heads=2)
        x = torch.randn(2, 5, 8)

        output, _ = attn(x, x, x)
        output.sum().backward()

        assert attn.out_proj.weight.grad is not None
        assert attn.out_proj.weight.grad.abs().sum() > 0
        assert attn.out_proj.bias.grad is not None
