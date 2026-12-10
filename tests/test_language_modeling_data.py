import warnings

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from agent_study.pytorch.language_modeling_data import create_next_token_dataset


def test_accepts_tensor_tokens_without_copy_warning():
    tokens = torch.tensor([0, 1, 2, 3, 4, 5])

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        dataset = create_next_token_dataset(tokens, seq_len=3)

    assert len(dataset) == 3


def test_creates_sliding_windows_with_labels_shifted_by_one_token():
    dataset = create_next_token_dataset([0, 1, 2, 3, 4, 5], seq_len=3)

    assert isinstance(dataset, TensorDataset)
    assert len(dataset) == 3
    inputs, labels = dataset.tensors
    assert torch.equal(inputs, torch.tensor([[0, 1, 2], [1, 2, 3], [2, 3, 4]]))
    assert torch.equal(labels, torch.tensor([[1, 2, 3], [2, 3, 4], [3, 4, 5]]))


def test_dataset_can_be_loaded_in_batches():
    dataset = create_next_token_dataset([0, 1, 2, 3, 4, 5], seq_len=3)

    batches = list(DataLoader(dataset, batch_size=2))

    assert batches[0][0].shape == (2, 3)
    assert batches[0][1].shape == (2, 3)
    assert torch.equal(batches[1][0], torch.tensor([[2, 3, 4]]))
    assert torch.equal(batches[1][1], torch.tensor([[3, 4, 5]]))


def test_returns_empty_dataset_when_tokens_cannot_form_a_sample():
    dataset = create_next_token_dataset([0, 1, 2], seq_len=3)

    assert len(dataset) == 0
    assert dataset.tensors[0].shape == (0, 3)
    assert dataset.tensors[1].shape == (0, 3)


def test_rejects_non_positive_sequence_lengths():
    with pytest.raises(ValueError, match="seq_len"):
        create_next_token_dataset([0, 1, 2], seq_len=0)


def test_creates_one_sample_when_tokens_are_seq_len_plus_one():
    dataset = create_next_token_dataset(
        [10, 20, 30, 40],
        seq_len=3,
    )

    assert len(dataset) == 1

    inputs, labels = dataset[0]

    assert torch.equal(
        inputs,
        torch.tensor([10, 20, 30]),
    )
    assert torch.equal(
        labels,
        torch.tensor([20, 30, 40]),
    )