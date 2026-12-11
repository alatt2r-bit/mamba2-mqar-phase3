import random

import torch
from torch import nn
from torch.nn import functional as F

from mamba2_block import Mamba2ReferenceBlock
from mqar_batch import make_batch


class MQARModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(129, 128)
        self.blocks = nn.ModuleList(
            [Mamba2ReferenceBlock(), Mamba2ReferenceBlock()]
        )
        self.norms = nn.ModuleList([nn.RMSNorm(128), nn.RMSNorm(128)])
        self.final_norm = nn.RMSNorm(128)
        self.readout = nn.Linear(128, 129)

    def forward(self, tokens):
        features = self.embedding(tokens)

        for norm, block in zip(self.norms, self.blocks):
            features = features + block(norm(features))

        return self.readout(self.final_norm(features))


if __name__ == "__main__":
    torch.manual_seed(42)

    tokens, targets, _ = make_batch(4, random.Random(42), "cuda")
    model = MQARModel().to("cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

    # Select only the positions where a query was asked.
    query_mask = targets != -100
    logits = model(tokens)
    query_logits = logits[query_mask]
    query_targets = targets[query_mask]
    loss = F.cross_entropy(query_logits, query_targets)

    assert logits.shape == (4, 256, 129)
    assert query_logits.shape == (32, 129)
    assert torch.isfinite(loss).item()

    biases = [block.dt_bias for block in model.blocks]
    before = [bias.detach().clone() for bias in biases]

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    assert all(
        torch.isfinite(bias).all().item() and not torch.equal(old, bias)
        for old, bias in zip(before, biases)
    )

    print("Model output:", list(logits.shape))
    print("Questions used in loss:", query_targets.numel())
    print(f"Training loss: {loss.item():.4f}")
    print("Both dt_bias tensors updated: True")