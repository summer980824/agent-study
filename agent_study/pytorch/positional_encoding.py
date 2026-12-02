import math
import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    """Add sinusoidal position information to a sequence of embeddings.

    The table is a deterministic function of the position, so it is registered
    as a buffer: it travels with the module (``.to(device)``, ``state_dict()``)
    but is never updated by an optimizer.

    Args:
        d_model: embedding dimension; odd values are allowed.
        max_len: longest sequence the table can encode.
        dropout: dropout applied to the sum of embedding and position encoding.
    """

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if max_len <= 0:
            raise ValueError(f"max_len must be positive, got {max_len}")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")

        self.d_model = d_model
        self.max_len = max_len

        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(max_len, dtype=torch.float).unsqueeze(1) # (max_len, 1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model)
        )                                                                       # (ceil(d_model/2),)

        # An odd d_model leaves one sine column without its cosine partner, so
        # each block takes only the frequencies it has room for.
        pe[:, 0::2] = torch.sin(position * div_term[: pe[:, 0::2].shape[1]])
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])

        self.register_buffer("pe", pe.unsqueeze(0))                             # (1, max_len, d_model)

    def forward(self, x):
        # x: (batch, seq_len, d_model)
        if x.dim() != 3:
            raise ValueError(
                f"expected a 3D input (batch, seq_len, d_model), got {x.dim()}D"
            )
        if x.size(-1) != self.d_model:
            raise ValueError(
                f"input feature size {x.size(-1)} does not match d_model {self.d_model}"
            )

        seq_len = x.size(-2)
        if seq_len > self.max_len:
            raise ValueError(
                f"sequence length {seq_len} exceeds max_len {self.max_len}"
            )

        pe = self.pe[:, :seq_len].to(dtype=x.dtype, device=x.device)
        return self.dropout(x + pe)
