import random

import torch

from mqar_data import make_example


def make_batch(batch_size, rng, device):
    examples = [make_example(rng) for _ in range(batch_size)]
    tokens, targets, distances = zip(*examples)

    return (
        torch.tensor(tokens, dtype=torch.long, device=device),
        torch.tensor(targets, dtype=torch.long, device=device),
        torch.tensor(distances, dtype=torch.long, device=device),
    )


if __name__ == "__main__":
    tokens, targets, distances = make_batch(4, random.Random(42), "cuda")
    query_counts = (targets != -100).sum(dim=1)

    assert tokens.shape == targets.shape == distances.shape == (4, 256)
    assert torch.all(query_counts == 8).item()

    print("Input shape:", list(tokens.shape))
    print("Target shape:", list(targets.shape))
    print("Questions per sequence:", query_counts.tolist())
    print("Device:", tokens.device)