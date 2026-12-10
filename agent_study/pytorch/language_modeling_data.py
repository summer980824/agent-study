import torch
from torch.utils.data import TensorDataset


def create_next_token_dataset(tokens, seq_len):
    """
    Create a dataset for next token prediction.

    Args:
        tokens (list or torch.Tensor): A sequence of token IDs.
        seq_len (int): The length of the input sequences.

    Returns:
        TensorDataset: A dataset whose samples are (input_ids, labels) pairs.
    """
    if seq_len <= 0:
        raise ValueError("seq_len must be greater than 0")

    token_ids = torch.as_tensor(tokens, dtype=torch.long)
    if len(token_ids) <= seq_len:
        empty = torch.empty((0, seq_len), dtype=torch.long)
        return TensorDataset(empty, empty.clone())

    inputs = token_ids[:-1].unfold(0, seq_len, 1)
    labels = token_ids[1:].unfold(0, seq_len, 1)

    return TensorDataset(inputs, labels)
