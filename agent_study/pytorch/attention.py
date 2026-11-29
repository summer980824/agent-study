import torch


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


def scaled_dot_product_attention(query, key, value):
    d_k = key.size(-1)

    scores = torch.matmul(query, key.transpose(-2, -1))

    scores = scores / (d_k ** 0.5)

    weights = torch.softmax(scores, dim=-1)

    output = torch.matmul(weights, value)

    return output, weights