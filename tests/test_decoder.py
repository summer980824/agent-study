import torch

from agent_study.pytorch.attention import causal_mask
from agent_study.pytorch.decoder import DecoderOnlyTransformer


def test_output_shape_is_batch_sequence_vocab():
    model = DecoderOnlyTransformer(
        vocab_size=11,
        d_model=8,
        num_heads=2,
        d_ff=16,
        num_layers=2,
        max_len=16,
    )
    input_ids = torch.randint(0, 11, (2, 5))

    logits = model(input_ids)

    assert logits.shape == (2, 5, 11)


def test_forward_matches_explicit_computation():
    torch.manual_seed(0)
    model = DecoderOnlyTransformer(
        vocab_size=11,
        d_model=8,
        num_heads=2,
        d_ff=16,
        num_layers=2,
        max_len=16,
    )
    model.eval()
    input_ids = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]])

    expected = model.token_embedding(input_ids)
    expected = model.position_encoding(expected)
    mask = causal_mask(input_ids.size(1), device=input_ids.device)
    for block in model.blocks:
        expected = block(expected, mask=mask)
    expected = model.final_norm(expected)
    expected = model.lm_head(expected)

    logits = model(input_ids)

    assert torch.allclose(logits, expected, atol=1e-6)


def test_causal_mask_prevents_prefix_logits_from_depending_on_future_tokens():
    torch.manual_seed(1)
    model = DecoderOnlyTransformer(
        vocab_size=11,
        d_model=8,
        num_heads=2,
        d_ff=16,
        num_layers=2,
        max_len=16,
    )
    model.eval()
    input_ids = torch.tensor([[1, 2, 3, 4, 5]])
    changed_input_ids = torch.tensor([[1, 2, 3, 7, 8]])

    logits = model(input_ids)
    changed_logits = model(changed_input_ids)

    assert torch.allclose(logits[:, :3], changed_logits[:, :3], atol=1e-6)
    assert not torch.allclose(logits[:, 3:], changed_logits[:, 3:], atol=1e-6)


def test_supplied_mask_is_combined_with_the_causal_mask():
    torch.manual_seed(2)
    model = DecoderOnlyTransformer(
        vocab_size=11,
        d_model=8,
        num_heads=2,
        d_ff=16,
        num_layers=1,
        max_len=16,
    )
    model.eval()
    input_ids = torch.tensor([[1, 2, 3, 4]])
    restricted_mask = causal_mask(4)
    restricted_mask[3, 0] = False

    causal_logits = model(input_ids)
    restricted_logits = model(input_ids, mask=restricted_mask)

    assert torch.allclose(
        causal_logits[:, :3], restricted_logits[:, :3], atol=1e-6
    )
    assert not torch.allclose(
        causal_logits[:, 3], restricted_logits[:, 3], atol=1e-6
    )


def test_gradients_reach_the_embedding_and_all_model_parameters():
    torch.manual_seed(3)
    model = DecoderOnlyTransformer(
        vocab_size=11,
        d_model=8,
        num_heads=2,
        d_ff=16,
        num_layers=2,
        max_len=16,
    )
    input_ids = torch.randint(0, 11, (2, 5))

    logits = model(input_ids)
    logits.sum().backward()

    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
