import math
import random

import torch
from torch import nn
from torch.nn import functional as F

from mqar_batch import make_batch


class Mamba2ReferenceBlock(nn.Module):
    """A small PyTorch reference block for the MQAR experiment."""

    def __init__(self):
        super().__init__()
        self.width = 128
        self.heads = 4
        self.head_dim = 64
        self.state_dim = 16
        self.inner = self.heads * self.head_dim
        self.conv_channels = self.inner + 2 * self.state_dim

        self.in_proj = nn.Linear(
            self.width, self.inner + self.conv_channels + self.heads, bias=False
        )
        self.conv = nn.Conv1d(
            self.conv_channels,
            self.conv_channels,
            kernel_size=4,
            padding=3,
            groups=self.conv_channels,
        )

        # Baseline: sample one initial time step per head on a log scale.
        dt = torch.exp(torch.empty(self.heads).uniform_(math.log(0.001), math.log(0.1)))
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.A_log = nn.Parameter(torch.empty(self.heads).uniform_(1, 16).log())
        self.skip = nn.Parameter(torch.ones(self.heads))

        self.norm = nn.RMSNorm(self.inner)
        self.out_proj = nn.Linear(self.inner, self.width, bias=False)

    def forward(self, features):
        batch, length, _ = features.shape

        gate, xbc, raw_dt = self.in_proj(features).split(
            [self.inner, self.conv_channels, self.heads], dim=-1
        )
        xbc = self.conv(xbc.transpose(1, 2))[..., :length].transpose(1, 2)
        x, b, c = F.silu(xbc).split(
            [self.inner, self.state_dim, self.state_dim], dim=-1
        )
        x = x.reshape(batch, length, self.heads, self.head_dim)

        dt = F.softplus(raw_dt + self.dt_bias)
        log_decay = -dt * self.A_log.exp()
        prefix = log_decay.cumsum(dim=1).transpose(1, 2)

        # At position i, use only information from positions j <= i.
        future = torch.ones(length, length, dtype=torch.bool, device=x.device).triu(1)
        log_retention = prefix.unsqueeze(-1) - prefix.unsqueeze(-2)
        retention = log_retention.masked_fill(future, -torch.inf).exp()

        read_write = c @ b.transpose(1, 2)
        weights = retention * read_write.unsqueeze(1)
        weighted_input = x * dt.unsqueeze(-1)

        y = torch.einsum("bhij,bjhp->bihp", weights, weighted_input)
        y = y + x * self.skip.view(1, 1, self.heads, 1)
        y = y.reshape(batch, length, self.inner)
        return self.out_proj(self.norm(y * F.silu(gate)))


if __name__ == "__main__":
    torch.manual_seed(42)
    tokens, _, _ = make_batch(4, random.Random(42), "cuda")
    embedding = nn.Embedding(129, 128).to("cuda")
    block = Mamba2ReferenceBlock().to("cuda")

    output = block(embedding(tokens))
    loss = output.square().mean()
    loss.backward()

    assert output.shape == (4, 256, 128)
    assert torch.isfinite(output).all().item()
    assert block.dt_bias.grad is not None
    assert torch.isfinite(block.dt_bias.grad).all().item()

    print("Block output:", list(output.shape))
    print("Device:", output.device)
    print("Finite dt_bias gradients: True")