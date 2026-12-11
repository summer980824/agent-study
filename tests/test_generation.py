from types import SimpleNamespace

import pytest
import torch
from torch import nn

from agent_study.pytorch.decoder import DecoderOnlyTransformer
from agent_study.pytorch.generation import generate_greedy, generate_sampling


class ScriptedModel(nn.Module):
    def __init__(self, logits_by_step, wrap_logits=False):
        super().__init__()
        self.logits_by_step = logits_by_step
        self.wrap_logits = wrap_logits
        self.inputs = []
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, input_ids):
        self.inputs.append(input_ids.detach().clone())
        logits = self.logits_by_step[len(self.inputs) - 1] * self.scale
        if self.wrap_logits:
            return SimpleNamespace(logits=logits)
        return logits


def logits_with_best_tokens(best_tokens, seq_len, vocab_size=4):
    logits = torch.zeros(len(best_tokens), seq_len, vocab_size)
    for batch_index, token_id in enumerate(best_tokens):
        logits[batch_index, -1, token_id] = 10.0
    return logits


def test_greedy_appends_argmax_tokens_for_each_batch_and_step():
    input_ids = torch.tensor([[1, 2], [3, 4]])
    original_input = input_ids.clone()
    model = ScriptedModel(
        [
            logits_with_best_tokens([2, 0], seq_len=2),
            logits_with_best_tokens([3, 1], seq_len=3),
        ]
    )

    generated = generate_greedy(model, input_ids, max_new_tokens=2)

    assert torch.equal(
        generated,
        torch.tensor([[1, 2, 2, 3], [3, 4, 0, 1]]),
    )
    assert torch.equal(model.inputs[0], input_ids)
    assert torch.equal(model.inputs[1], torch.tensor([[1, 2, 2], [3, 4, 0]]))
    assert torch.equal(input_ids, original_input)


def test_greedy_uses_only_the_last_positions_logits():
    input_ids = torch.tensor([[1, 2, 3]])
    logits = torch.tensor(
        [[
            [0.0, 0.0, 10.0],
            [0.0, 10.0, 0.0],
            [10.0, 0.0, 0.0],
        ]]
    )
    model = ScriptedModel([logits])

    generated = generate_greedy(model, input_ids, max_new_tokens=1)

    assert torch.equal(generated, torch.tensor([[1, 2, 3, 0]]))


def test_greedy_accepts_an_output_object_with_logits():
    model = ScriptedModel(
        [logits_with_best_tokens([1], seq_len=1)],
        wrap_logits=True,
    )

    generated = generate_greedy(model, torch.tensor([[3]]), max_new_tokens=1)

    assert torch.equal(generated, torch.tensor([[3, 1]]))


def test_sampling_softmaxes_last_logits_and_appends_sampled_tokens(monkeypatch):
    logits = logits_with_best_tokens([2, 2], seq_len=2, vocab_size=3)
    logits[:, -1] = torch.tensor([[0.0, 1.0, 2.0], [3.0, 1.0, 2.0]])
    model = ScriptedModel([logits])
    captured = {}

    def fake_multinomial(probabilities, num_samples):
        captured["probabilities"] = probabilities
        captured["num_samples"] = num_samples
        return torch.tensor([[2], [0]])

    monkeypatch.setattr(torch, "multinomial", fake_multinomial)

    generated = generate_sampling(
        model,
        torch.tensor([[1, 2], [3, 4]]),
        max_new_tokens=1,
    )

    assert torch.equal(generated, torch.tensor([[1, 2, 2], [3, 4, 0]]))
    assert captured["num_samples"] == 1
    assert torch.allclose(
        captured["probabilities"],
        torch.softmax(logits[:, -1, :], dim=-1),
    )


def test_sampling_feeds_each_generated_sequence_back_into_the_model(monkeypatch):
    model = ScriptedModel(
        [
            logits_with_best_tokens([0], seq_len=1),
            logits_with_best_tokens([0], seq_len=2),
        ]
    )
    sampled_tokens = iter([torch.tensor([[1]]), torch.tensor([[2]])])

    monkeypatch.setattr(
        torch,
        "multinomial",
        lambda probabilities, num_samples: next(sampled_tokens),
    )

    generated = generate_sampling(model, torch.tensor([[5]]), max_new_tokens=2)

    assert torch.equal(generated, torch.tensor([[5, 1, 2]]))
    assert torch.equal(model.inputs[1], torch.tensor([[5, 1]]))


@pytest.mark.parametrize("generate", [generate_greedy, generate_sampling])
@pytest.mark.parametrize("max_new_tokens", [0, -1])
def test_non_positive_new_tokens_return_the_prompt_without_calling_the_model(
    generate,
    max_new_tokens,
):
    input_ids = torch.tensor([[1, 2, 3]])
    model = ScriptedModel([])

    generated = generate(model, input_ids, max_new_tokens=max_new_tokens)

    assert torch.equal(generated, input_ids)
    assert model.inputs == []


@pytest.mark.parametrize("generate", [generate_greedy, generate_sampling])
def test_generation_uses_evaluation_mode_and_disables_gradients(generate):
    model = ScriptedModel([logits_with_best_tokens([1], seq_len=1)])
    model.train()

    with torch.enable_grad():
        generated = generate(model, torch.tensor([[0]]), max_new_tokens=1)

    assert not model.training
    assert not generated.requires_grad
    assert model.scale.grad is None


@pytest.mark.parametrize("generate", [generate_greedy, generate_sampling])
def test_only_the_most_recent_context_window_is_passed_to_the_model(generate):
    torch.manual_seed(0)
    model = DecoderOnlyTransformer(
        vocab_size=7,
        d_model=8,
        num_heads=2,
        d_ff=16,
        num_layers=1,
        max_len=3,
    )
    input_ids = torch.tensor([[1, 2, 3, 4]])
    model_inputs = []

    def capture_input(module, args):
        model_inputs.append(args[0].detach().clone())

    hook = model.register_forward_pre_hook(capture_input)
    try:
        generated = generate(model, input_ids, max_new_tokens=2)
    finally:
        hook.remove()

    assert generated.shape == (1, 6)
    assert torch.equal(generated[:, :4], input_ids)
    assert len(model_inputs) == 2
    assert torch.equal(model_inputs[0], torch.tensor([[2, 3, 4]]))
    assert torch.equal(model_inputs[1], generated[:, 2:5])
    assert all(model_input.shape == (1, 3) for model_input in model_inputs)


@pytest.mark.parametrize("generate", [generate_greedy, generate_sampling])
def test_decoder_only_transformer_can_generate_tokens(generate):
    torch.manual_seed(0)
    model = DecoderOnlyTransformer(
        vocab_size=7,
        d_model=8,
        num_heads=2,
        d_ff=16,
        num_layers=1,
        max_len=8,
    )
    input_ids = torch.tensor([[1, 2], [3, 4]])

    generated = generate(model, input_ids, max_new_tokens=2)

    assert generated.shape == (2, 4)
    assert generated.dtype == torch.long
    assert torch.equal(generated[:, :2], input_ids)
    assert torch.all((generated[:, 2:] >= 0) & (generated[:, 2:] < 7))
