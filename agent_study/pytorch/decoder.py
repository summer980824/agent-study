from torch import nn

from agent_study.pytorch.attention import causal_mask
from agent_study.pytorch.block import TransformerBlock
from agent_study.pytorch.positional_encoding import SinusoidalPositionalEncoding

class DecoderOnlyTransformer(nn.Module):
    def __init__(self, vocab_size=100,
        d_model=16,
        num_heads=4,
        d_ff=64,
        num_layers=2,
        max_len=128):
        super().__init__()
        self.token_embedding = nn.Embedding(
            vocab_size,
            d_model,
        )

        self.position_encoding = SinusoidalPositionalEncoding(
            d_model,
            max_len=max_len,
        )

        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff)
            for _ in range(num_layers)
        ])

        self.final_norm = nn.LayerNorm(d_model)

        self.lm_head = nn.Linear(
            d_model,
            vocab_size,
        )


    def forward(self, x, mask=None):
        x = self.token_embedding(x)
        x = self.position_encoding(x)

        causal = causal_mask(
            x.size(1),
            device=x.device,
        )
        mask = causal if mask is None else causal & mask

        for block in self.blocks:
            x = block(x, mask=mask)

        x = self.final_norm(x)
        logits = self.lm_head(x)

        return logits