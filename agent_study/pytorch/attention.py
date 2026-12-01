import torch
from torch import nn


def simple_attention(query, key, value):
    scores = torch.matmul(query, key.transpose(-2, -1))
    weights = torch.softmax(scores, dim=-1)
    output = torch.matmul(weights, value)
    return output, weights

def self_attention(x, w_q, w_k, w_v):
    q = torch.matmul(x, w_q)
    k = torch.matmul(x, w_k)
    v = torch.matmul(x, w_v)
    return simple_attention(q, k, v)


def scaled_dot_product_attention(query, key, value, mask=None):
    d_k = key.size(-1)

    scores = torch.matmul(query, key.transpose(-2, -1))

    scores = scores / (d_k ** 0.5)

    if mask is not None:
        if mask.dtype != torch.bool:
            raise TypeError("mask must be a boolean tensor")

        scores = scores.masked_fill(~mask, float("-inf"))

    weights = torch.softmax(scores, dim=-1)

    output = torch.matmul(weights, value)

    return output, weights


def causal_mask(seq_len, device=None):
    return torch.tril(
        torch.ones(
            seq_len,
            seq_len,
            dtype=torch.bool,
            device=device,
        )
    )



class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()

        if num_heads <= 0:
            raise ValueError("num_heads must be a positive integer")

        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def _split_heads(self, x):
        batch, seq_len, _ = x.shape
        return x.view(batch, seq_len, self.num_heads, self.d_k).transpose(1, 2)

    def _merge_heads(self, x):
        batch, _, seq_len, d_k = x.shape
        return (
            x.transpose(1, 2)
            .contiguous()
            .view(batch, seq_len, self.num_heads * d_k)
        )

    def forward(self, query, key, value, mask=None):
        unbatched = query.dim() == 2
        if unbatched:
            query = query.unsqueeze(0)
            key = key.unsqueeze(0)
            value = value.unsqueeze(0)

        q = self._split_heads(self.w_q(query))
        k = self._split_heads(self.w_k(key))
        v = self._split_heads(self.w_v(value))

        output, weights = scaled_dot_product_attention(q, k, v, mask=mask)

        output = self._merge_heads(output)
        output = self.out_proj(output)

        if unbatched:
            output = output.squeeze(0)
            weights = weights.squeeze(0)

        return output, weights
