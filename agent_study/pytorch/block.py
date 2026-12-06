from torch import nn

from agent_study.pytorch.attention import MultiHeadAttention
from agent_study.pytorch.feed_forward import FeedForwardNetwork
from agent_study.pytorch.residual import ResidualConnection


class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.mha = MultiHeadAttention(d_model, num_heads)
        self.ffn = FeedForwardNetwork(d_model, d_ff)
        self.residual = ResidualConnection()

    def forward(self, x, mask=None):
        normalized = self.norm1(x)

        attn_output, _ = self.mha(
            normalized, normalized, normalized, mask=mask
        )

        x = self.residual(x, attn_output)

        normalized = self.norm2(x)

        ffn_output = self.ffn(normalized)

        x = self.residual(x, ffn_output)
        return x
