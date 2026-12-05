from torch import nn


class ResidualConnection(nn.Module):
    def forward(self, x, sublayer_output):
        return x + sublayer_output