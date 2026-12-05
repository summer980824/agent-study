from torch import nn


class ResidualConnection(nn.Module):
    def forward(self, x, sublayer_output):
        if x.shape != sublayer_output.shape:
            raise ValueError(
                "Residual input shapes must match"
            )

        return x + sublayer_output