import math

import pytest
import torch
from torch import nn

from agent_study.pytorch.train_mini_transformer import train


class ScalarLogitsModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))

    def forward(self, inputs):
        logits = torch.tensor([0.0, 1.0]).expand(*inputs.shape, 2)
        return logits * self.weight


def test_updates_parameters_once_per_batch():
    model = ScalarLogitsModel()
    inputs = torch.zeros((1, 1), dtype=torch.long)
    labels = torch.zeros((1, 1), dtype=torch.long)
    batches = [(inputs, labels), (inputs, labels)]

    train(batches, model, vocab_size=2, epochs=1)

    assert model.weight.item() == pytest.approx(0.998, abs=1e-6)


class FixedLogitsModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(torch.tensor(0.0))

    def forward(self, inputs):
        logits = torch.where(
            (inputs == 0).unsqueeze(-1),
            torch.tensor([math.log(2), 0.0]),
            torch.tensor([0.0, math.log(3)]),
        )
        return logits + self.dummy * 0


def test_epoch_loss_is_weighted_by_the_number_of_tokens():
    model = FixedLogitsModel()
    batches = [
        (
            torch.zeros((1, 2), dtype=torch.long),
            torch.zeros((1, 2), dtype=torch.long),
        ),
        (
            torch.ones((1, 1), dtype=torch.long),
            torch.ones((1, 1), dtype=torch.long),
        ),
    ]

    loss_history = train(batches, model, vocab_size=2, epochs=1)

    assert loss_history == pytest.approx([math.log(3) / 3])


def test_puts_model_in_training_mode():
    model = FixedLogitsModel()
    model.eval()
    inputs = torch.zeros((1, 1), dtype=torch.long)
    labels = torch.zeros((1, 1), dtype=torch.long)

    train([(inputs, labels)], model, vocab_size=2, epochs=1)

    assert model.training


def test_rejects_batches_without_tokens():
    model = FixedLogitsModel()

    with pytest.raises(ValueError, match="at least one token"):
        train([], model, vocab_size=2, epochs=1)
